# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Axolotl AI

"""The TRL adapter against TRL's own packing: kwargs from collated batches in either
format, chain rows and batchers, and ``layer_types`` hidden from TRL's check."""

import collections
import dataclasses
import math

import numpy as np
import pytest
import torch
from tree_recurrence import TreePlan
from tree_recurrence.integrations.trl import (
    hidden_layer_types,
    sample_boundaries,
    tree_kwargs_from_batch,
)
from tree_testing import branching_sequences, pack

pytest.importorskip("trl")
from tree_recurrence.integrations import trl as trl_integration  # noqa: E402
from tree_recurrence.integrations._trl_compat import (  # noqa: E402
    async_grpo_attr,
    in_trainer_module,
    packing_module,
)
from tree_recurrence.integrations.trl import (  # noqa: E402
    ChainRow,
    ChainTokenBudgetBatcher,
)

# TRL 1.18+ keeps async GRPO in trl.trainer; TRL 1.17 in trl.experimental
NEW_TRL = in_trainer_module()
packing = packing_module(load=True)
TreeRow = async_grpo_attr("TreeRow")
if NEW_TRL:
    from trl.trainer.async_grpo_trainer import RolloutSample
else:
    from trl.experimental.async_grpo.async_rollout_worker import RolloutSample


def unsampled(n_tokens):
    """The per-token sampler record of a sample drawn without top-k/top-p truncation or
    sampler log-probs, for the fields this TRL's ``RolloutSample`` has."""
    fields = {
        "sampling_mask": [[] for _ in range(n_tokens)],
        "sampler_ids": np.full((n_tokens, 0), -1, dtype=np.int64),
        "sampler_log_probs": np.full((n_tokens, 0), -math.inf, dtype=np.float32),
    }
    names = {field.name for field in dataclasses.fields(RolloutSample)}
    return {name: value for name, value in fields.items() if name in names}


def samples(sequences):
    return [
        {
            "input_ids": np.asarray(ids),
            "completion_mask": np.asarray([0] * 4 + [1] * (len(ids) - 4)),
            "old_log_probs": np.zeros(len(ids), np.float32),
            **unsampled(len(ids)),
            "advantage": 1.0,
            "group_id": i // 4,
        }
        for i, ids in enumerate(sequences)
    ]


def _plain(value):
    return value.tolist() if isinstance(value, torch.Tensor) else value


def _same_plan(a, b):
    for name in ("cu_seqlens", "parents", "depths", "kv_index", "cu_seqlens_k"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def _collated(rows, pad):
    """Rows padded to a batch as TRL's collator does, with ``pad`` for tree indices."""
    packed = [row.pack() for row in rows]
    batch = {}
    for key in packed[0]:
        if not key.startswith("tree_"):
            continue
        width = max(len(p[key]) for p in packed)
        batch[key] = torch.stack(
            [
                torch.cat([p[key], p[key].new_full((width - len(p[key]),), pad)])
                for p in packed
            ]
        )
    return packed, batch


def test_trl_rows_and_our_test_packer_agree():
    sequences = branching_sequences()
    row = TreeRow()
    for sample in samples(sequences):
        row.add(sample)
    packed = row.pack()
    ours = pack(sequences)
    assert packed["input_ids"].tolist() == ours.input_ids.tolist()
    trl_tree = {
        k: packed[k]
        for k in ("tree_kv_index", "tree_cu_seqlens_q", "tree_cu_seqlens_k")
    }
    _same_plan(TreePlan.from_kwargs(trl_tree), TreePlan.from_kwargs(ours.kwargs()))


def test_batch_of_trl_rows():
    """TRL's own rows, padded as its collator pads them: TRL 1.16 pads the tree with
    ``-1``; TRL 1.17 pads it with ``0`` and reads it back with ``unpad_tree``."""
    sequences = branching_sequences()
    rows = [TreeRow(), TreeRow()]
    for sample in samples(sequences):
        rows[0].add(sample)
    for sample in samples(sequences[:2]):
        rows[1].add(sample)
    unpad_tree = getattr(packing, "unpad_tree", None)
    packed, batch = _collated(rows, pad=-1 if unpad_tree is None else 0)
    for rank, row in enumerate(packed):
        inputs = {k: v[rank : rank + 1] for k, v in batch.items()}
        tree = tree_kwargs_from_batch(inputs)
        for key in ("tree_kv_index", "tree_cu_seqlens_q", "tree_cu_seqlens_k"):
            assert tree[key].tolist() == row[key].tolist()
        assert tree["tree_max_seqlen_q"] == int(row["tree_cu_seqlens_q"].diff().max())
        assert tree["tree_max_seqlen_k"] == int(row["tree_cu_seqlens_k"].diff().max())
        if unpad_tree is not None:
            expected = unpad_tree(inputs)
            assert {k: _plain(v) for k, v in tree.items()} == {
                k: _plain(v) for k, v in expected.items()
            }


def test_batch_of_trl_7686():
    """huggingface/trl#7686's collated tree: 0 padding, sizes in tree_sizes."""
    first, second = pack(branching_sequences()), pack(branching_sequences()[:2])
    batch = {}
    for name, attribute in (
        ("tree_kv_index", "kv_index"),
        ("tree_cu_seqlens_q", "cu_seqlens_q"),
        ("tree_cu_seqlens_k", "cu_seqlens_k"),
        ("tree_segment_parents", "parents"),
        ("tree_segment_depths", "depths"),
    ):
        a, b = getattr(first, attribute), getattr(second, attribute)
        b = torch.cat([b, b.new_zeros(len(a) - len(b))])
        batch[name] = torch.stack([a, b])
    sizes = []
    for packed in (first, second):
        lengths, depths = packed.cu_seqlens_q.diff(), packed.depths.tolist()
        sizes.append(
            [
                int(lengths.max()),
                int(packed.cu_seqlens_k.diff().max()),
                len(packed.kv_index),
                int(((lengths + 63) // 64).sum()),
            ]
            + [depths.count(d) for d in range(max(depths) + 1)]
        )
    width = max(map(len, sizes))
    batch["tree_sizes"] = torch.tensor([s + [0] * (width - len(s)) for s in sizes])
    for rank, packed in enumerate((first, second)):
        tree = tree_kwargs_from_batch({k: v[rank : rank + 1] for k, v in batch.items()})
        _same_plan(TreePlan.from_kwargs(tree), TreePlan.from_kwargs(packed.kwargs()))
        assert tree["tree_level_sizes"] == packed.kwargs("trl-7686")["tree_level_sizes"]


def test_chain_rows_share_nothing():
    row = ChainRow()
    for sample in samples(branching_sequences()):
        row.add(sample)
    packed = row.pack()
    tree = {
        k: packed[k]
        for k in ("tree_kv_index", "tree_cu_seqlens_q", "tree_cu_seqlens_k")
    }
    plan = TreePlan.from_kwargs(tree)
    assert plan.num_levels == 1
    assert plan.lengths.tolist() == [len(s) for s in branching_sequences()]
    boundaries = sample_boundaries(tree)
    assert boundaries["cu_seq_lens_q"] is tree["tree_cu_seqlens_q"]
    assert boundaries["max_length_q"] == max(plan.lengths)


BATCHERS = ["token_budget"] + ([] if NEW_TRL else ["fixed_count"])


@pytest.mark.parametrize("batcher", BATCHERS)
def test_chain_batchers(batcher):
    data = samples(branching_sequences())
    if batcher == "token_budget":
        batches = ChainTokenBudgetBatcher(
            data, num_processes=2, token_budget=40, metrics={}
        )
    else:
        batches = trl_integration.ChainFixedCountBatcher(
            data, num_processes=2, microbatch_size=6
        )
    rows = [row for micro_batch in batches for row in micro_batch]
    assert rows and all(isinstance(row, ChainRow) for row in rows)
    for row in rows:
        assert len(row.tokens) == sum(len(s["input_ids"]) for s in row.samples)


def test_hidden_layer_types():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3_5TextConfig(
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"]
    )

    class Model:
        pass

    model = Model()
    model.config = config
    with hidden_layer_types(model):
        assert config.layer_types is None
    assert config.layer_types == ["linear_attention", "full_attention"]


def test_the_fixed_count_batcher_follows_trl():
    """``ChainFixedCountBatcher`` exists exactly where TRL has ``FixedCountBatcher``."""
    has = async_grpo_attr("FixedCountBatcher") is not None
    assert has is (not NEW_TRL)
    assert hasattr(trl_integration, "ChainFixedCountBatcher") is has


def test_an_oversize_sample_is_counted_under_trl_s_metric():
    """TRL 1.18 renamed the batchers' ``*_total`` metrics ``*_count``."""
    data = samples(branching_sequences())
    metrics: collections.defaultdict = collections.defaultdict(list)
    batches = ChainTokenBudgetBatcher(
        data, num_processes=2, token_budget=4, metrics=metrics
    )
    assert list(batches) == []
    name = "count" if NEW_TRL else "total"
    assert dict(metrics) == {f"batch/dropped_oversize_{name}": [1.0] * len(data)}
