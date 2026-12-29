"""
This module contains unit tests for the `freeze_layers_except` function.

The `freeze_layers_except` function is used to freeze layers in a model, except for the specified layers.
The unit tests in this module verify the behavior of the `freeze_layers_except` function in different scenarios.
"""

import re
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import PretrainedConfig

from axolotl.train import setup_model_and_tokenizer
from axolotl.utils.config import validate_config
from axolotl.utils.dict import DictDefault
from axolotl.utils.freeze import (
    LayerNamePattern,
    _escape_literal_dots,
    freeze_layers_except,
)

ZERO = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
ONE_TO_TEN = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]


class TestFreezeLayersExcept(unittest.TestCase):
    """
    A test case class for the `freeze_layers_except` function.
    """

    def setUp(self):
        self.model = _TestModel()

    def test_freeze_layers_with_dots_in_name(self):
        freeze_layers_except(self.model, ["features.layer"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

    def test_freeze_layers_without_dots_in_name(self):
        freeze_layers_except(self.model, ["classifier"])
        self.assertFalse(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertTrue(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

    def test_freeze_layers_regex_patterns(self):
        # The second pattern cannot match because only characters 'a' to 'c' are allowed after the word 'class', whereas it should be matching the character 'i'.
        freeze_layers_except(self.model, [r"^features.[a-z]+.weight$", r"class[a-c]+"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

    def test_all_layers_frozen(self):
        freeze_layers_except(self.model, [])
        self.assertFalse(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be frozen.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

    def test_all_layers_unfrozen(self):
        freeze_layers_except(self.model, ["features.layer", "classifier"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertTrue(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be trainable.",
        )

    def test_freeze_layers_with_range_pattern_start_end(self):
        freeze_layers_except(self.model, ["features.layer[1:5]"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

        self._assert_gradient_output(
            [
                ZERO,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ZERO,
                ZERO,
                ZERO,
                ZERO,
                ZERO,
            ]
        )

    def test_freeze_layers_with_range_pattern_single_index(self):
        freeze_layers_except(self.model, ["features.layer[5]"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

        self._assert_gradient_output(
            [ZERO, ZERO, ZERO, ZERO, ZERO, ONE_TO_TEN, ZERO, ZERO, ZERO, ZERO]
        )

    def test_freeze_layers_with_range_pattern_start_omitted(self):
        freeze_layers_except(self.model, ["features.layer[:5]"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

        self._assert_gradient_output(
            [
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ZERO,
                ZERO,
                ZERO,
                ZERO,
                ZERO,
            ]
        )

    def test_freeze_layers_with_range_pattern_end_omitted(self):
        freeze_layers_except(self.model, ["features.layer[4:]"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

        self._assert_gradient_output(
            [
                ZERO,
                ZERO,
                ZERO,
                ZERO,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
            ]
        )

    def test_freeze_layers_with_range_pattern_merge_included(self):
        freeze_layers_except(self.model, ["features.layer[4:]", "features.layer[5:6]"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

        self._assert_gradient_output(
            [
                ZERO,
                ZERO,
                ZERO,
                ZERO,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
            ]
        )

    def test_freeze_layers_with_range_pattern_merge_intersect(self):
        freeze_layers_except(self.model, ["features.layer[4:7]", "features.layer[6:8]"])
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

        self._assert_gradient_output(
            [
                ZERO,
                ZERO,
                ZERO,
                ZERO,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ONE_TO_TEN,
                ZERO,
                ZERO,
            ]
        )

    def test_freeze_layers_with_range_pattern_merge_separate(self):
        freeze_layers_except(
            self.model,
            ["features.layer[1:2]", "features.layer[3:4]", "features.layer[5:6]"],
        )
        self.assertTrue(
            self.model.features.layer.weight.requires_grad,
            "model.features.layer should be trainable.",
        )
        self.assertFalse(
            self.model.classifier.weight.requires_grad,
            "model.classifier should be frozen.",
        )

        self._assert_gradient_output(
            [
                ZERO,
                ONE_TO_TEN,
                ZERO,
                ONE_TO_TEN,
                ZERO,
                ONE_TO_TEN,
                ZERO,
                ZERO,
                ZERO,
                ZERO,
            ]
        )

    def _assert_gradient_output(self, expected):
        input_tensor = torch.tensor([ONE_TO_TEN], dtype=torch.float32)

        self.model.features.layer.weight.grad = None  # Reset gradients
        output = self.model.features.layer(input_tensor)
        loss = output.sum()
        loss.backward()

        expected_grads = torch.tensor(expected)
        torch.testing.assert_close(
            self.model.features.layer.weight.grad, expected_grads
        )


class _SubLayerModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(10, 10)


class _TestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = _SubLayerModule()
        self.classifier = nn.Linear(10, 2)


class _MultiLayerBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Linear(10, 10, bias=False)
        self.layers = nn.ModuleDict(
            {
                "0": nn.Linear(10, 10),
                "1": nn.Linear(10, 10),
                "10": nn.Linear(10, 10),
            }
        )
        self.layers_extra = nn.Linear(10, 10)
        self.vision_tower = nn.Linear(10, 10)


class _MultiLayerTestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _MultiLayerBackbone()
        self.lm_head = nn.Linear(10, 10, bias=False)


class TestLayerNamePatternDotEscaping(unittest.TestCase):
    """
    Unit tests for `_escape_literal_dots` and `LayerNamePattern` regex handling.
    """

    def test_bare_dots_match_literal_periods_only(self):
        pat = LayerNamePattern(r"^features.layer.weight$")
        self.assertTrue(pat.match("features.layer.weight"))
        self.assertFalse(pat.match("featuresXlayer.weight"))
        self.assertFalse(pat.match("features.layer_weight"))

    def test_already_escaped_dots_not_double_escaped(self):
        self.assertEqual(
            _escape_literal_dots(r"^model\.layers\.0\.weight$"),
            r"^model\.layers\.0\.weight$",
        )
        pat = LayerNamePattern(r"^model\.layers\.0\.weight$")
        self.assertTrue(pat.match("model.layers.0.weight"))
        self.assertFalse(pat.match(r"model\Xlayers\X0\Xweight"))
        self.assertFalse(pat.match("modelXlayersX0Xweight"))

    def test_escaped_dot_followed_by_dot_star(self):
        self.assertEqual(
            _escape_literal_dots(r"^model.layers\..*"),
            r"^model\.layers\..*",
        )
        pat = LayerNamePattern(r"^model.layers\..*")
        self.assertTrue(pat.match("model.layers.0.self_attn.q_proj.weight"))
        self.assertTrue(pat.match("model.layers.12.mlp.weight"))
        self.assertFalse(pat.match("model.layers_extra.weight"))
        self.assertFalse(pat.match(r"model.layers\a"))

    def test_dot_star_wildcard_anchored_and_infix(self):
        anchored = LayerNamePattern(r"^model.language_model.*$")
        self.assertTrue(anchored.match("model.language_model.layers.0.weight"))
        self.assertTrue(anchored.match("model.language_model"))

        infix = LayerNamePattern(r"^model.layers.*.self_attn$")
        self.assertTrue(infix.match("model.layers.0.self_attn"))
        self.assertTrue(infix.match("model.layers.12.self_attn"))
        self.assertFalse(infix.match("model.layers.0.mlp"))

    def test_bare_dot_followed_by_quantified_wildcard(self):
        star = LayerNamePattern(r"^model.layers..*.weight$")
        self.assertTrue(star.match("model.layers.0.weight"))
        self.assertTrue(star.match("model.layers.0.mlp.weight"))
        self.assertFalse(star.match("model.layers_0.weight"))

        plus = LayerNamePattern(r"^model.layers..+.weight$")
        self.assertTrue(plus.match("model.layers.0.weight"))
        self.assertFalse(plus.match("model.layers..weight"))
        self.assertFalse(plus.match("model.layers_0.weight"))

    def test_dot_plus_and_dot_question_and_brace_quantifiers(self):
        plus = LayerNamePattern(r"^model.layers.+.weight$")
        self.assertTrue(plus.match("model.layers.0.weight"))

        q_wildcard = LayerNamePattern(r"^model.layers\..?.weight$")
        self.assertTrue(q_wildcard.match("model.layers.0.weight"))
        self.assertTrue(q_wildcard.match("model.layers..weight"))
        self.assertFalse(q_wildcard.match("model.layers.10.weight"))

        q_literal_dot = LayerNamePattern(r"^model.layers\.?.weight$")
        self.assertTrue(q_literal_dot.match("model.layers..weight"))
        self.assertTrue(q_literal_dot.match("model.layers.weight"))
        self.assertFalse(q_literal_dot.match("model.layersX.weight"))

        star_literal_dot = LayerNamePattern(r"^model.layers\.\.*$")
        self.assertTrue(star_literal_dot.match("model.layers."))
        self.assertTrue(star_literal_dot.match("model.layers..."))
        self.assertFalse(star_literal_dot.match("model.layers.0"))

        brace = LayerNamePattern(r"^model.layers\..{1,2}\.weight$")
        self.assertTrue(brace.match("model.layers.0.weight"))
        self.assertTrue(brace.match("model.layers.12.weight"))
        self.assertFalse(brace.match("model.layers.123.weight"))

        brace_upper_only = LayerNamePattern(r"^model.layers\..{,2}\.weight$")
        self.assertTrue(brace_upper_only.match("model.layers..weight"))
        self.assertTrue(brace_upper_only.match("model.layers.12.weight"))
        self.assertFalse(brace_upper_only.match("model.layers.123.weight"))

        lazy = LayerNamePattern(r"^model\.layers\..*?\.weight$")
        self.assertTrue(lazy.match("model.layers.0.mlp.weight"))

        self.assertEqual(
            _escape_literal_dots(r"^model.{foo}.weight$"),
            r"^model\.{foo}\.weight$",
        )

    def test_brace_quantifiers_follow_python_re(self):
        # `{,}` is `*` in Python's re
        open_brace = LayerNamePattern(r"^model.layers\..{,}\.weight$")
        self.assertTrue(open_brace.match("model.layers.0.mlp.weight"))
        self.assertFalse(open_brace.match("model.layers_extra.weight"))

        # re takes only ASCII digits in a quantifier, and `{}` is literal
        self.assertEqual(_escape_literal_dots("a.{\uff11\uff12}"), "a\\.{\uff11\uff12}")
        self.assertEqual(_escape_literal_dots("a.{}"), r"a\.{}")

    def test_inline_comments_do_not_open_character_classes(self):
        pat = LayerNamePattern(r"^(?# [)model.layers.1.")
        self.assertTrue(pat.match("model.layers.1.weight"))
        self.assertFalse(pat.match("model.layers.10.weight"))

        self.assertEqual(_escape_literal_dots(r"(?# a.b \)[)c.d"), r"(?# a.b \)[)c\.d")
        self.assertEqual(_escape_literal_dots(r"[(?#].a.b"), r"[(?#]\.a\.b")
        with self.assertRaises(re.error):
            LayerNamePattern("model.(?# unclosed")

    def test_character_classes_preserved(self):
        dot_class = LayerNamePattern(r"^model[.]layers\.0$")
        self.assertTrue(dot_class.match("model.layers.0"))
        self.assertFalse(dot_class.match("modelXlayers.0"))

        escaped_dot_class = LayerNamePattern(r"^model[\.]layers$")
        self.assertTrue(escaped_dot_class.match("model.layers"))
        self.assertFalse(escaped_dot_class.match(r"model\layers"))

        negated_dot = LayerNamePattern(r"^model\.layers\.[^.]+\.weight$")
        self.assertTrue(negated_dot.match("model.layers.0.weight"))
        self.assertFalse(negated_dot.match("model.layers.0.mlp.weight"))

        negated_escaped_dot = LayerNamePattern(r"^model\.layers\.[^\.]+\.weight$")
        self.assertTrue(negated_escaped_dot.match("model.layers.0.weight"))
        self.assertTrue(negated_escaped_dot.match(r"model.layers.a\b.weight"))
        self.assertFalse(negated_escaped_dot.match("model.layers.0.mlp.weight"))

        self.assertEqual(
            _escape_literal_dots(r"^model[]a.].weight$"),
            r"^model[]a.]\.weight$",
        )
        self.assertEqual(
            _escape_literal_dots(r"^model[^]a.].weight$"),
            r"^model[^]a.]\.weight$",
        )
        self.assertEqual(
            _escape_literal_dots(r"^model[\]].weight$"),
            r"^model[\]]\.weight$",
        )
        self.assertEqual(
            _escape_literal_dots(r"^model[\\].weight$"),
            r"^model[\\]\.weight$",
        )

    def test_backslash_parity_and_escaped_bracket(self):
        self.assertEqual(_escape_literal_dots(r"a\.b"), r"a\.b")
        self.assertEqual(_escape_literal_dots(r"a\\.b"), r"a\\\.b")
        self.assertEqual(_escape_literal_dots(r"a\\\.b"), r"a\\\.b")
        self.assertEqual(_escape_literal_dots(r"a\\.*"), r"a\\.*")
        self.assertEqual(_escape_literal_dots(r"a\[.b"), r"a\[\.b")

    def test_negative_lookahead_and_alternation(self):
        neg = LayerNamePattern(r"^(?!model.vision_tower).*$")
        self.assertTrue(neg.match("model.language_model.layers.0.weight"))
        self.assertTrue(neg.match("lm_head.weight"))
        self.assertFalse(neg.match("model.vision_tower.encoder.weight"))

        alt = LayerNamePattern(r"^model.(embed_tokens|lm_head).weight$")
        self.assertTrue(alt.match("model.embed_tokens.weight"))
        self.assertTrue(alt.match("model.lm_head.weight"))
        self.assertFalse(alt.match("modelXlm_head.weight"))

    def test_trailing_literal_dot(self):
        pat = LayerNamePattern(r"transformer.blocks.[0-7].")
        self.assertTrue(pat.match("transformer.blocks.3.norm.weight"))
        self.assertFalse(pat.match("transformer.blocks.30.norm.weight"))

    def test_range_pattern_with_escaped_dots_and_wildcards(self):
        pat = LayerNamePattern(r"^model\.layers\..*\.weight$[1:5]")
        self.assertEqual(pat.range, (1, 5))
        self.assertTrue(pat.match("model.layers.0.self_attn.weight"))
        self.assertFalse(pat.match("model.layers_extra.weight"))

    def test_invalid_regex_still_raises(self):
        with self.assertRaises(re.error):
            LayerNamePattern("model.layers\\")
        with self.assertRaises(re.error):
            LayerNamePattern("model.[unclosed")

    def test_match_anywhere_default_false_preserves_prefix_matching(self):
        # Default match_anywhere=False keeps re.match() backward compatibility
        default_pat = LayerNamePattern("embed_tokens")
        self.assertFalse(default_pat.match_anywhere)
        self.assertTrue(default_pat.match("embed_tokens.weight"))
        self.assertFalse(default_pat.match("model.embed_tokens.weight"))

        # Protects multimodal vision_model.layers.0 from matching unanchored model.layers.0
        layers_pat = LayerNamePattern("model.layers.0")
        self.assertTrue(layers_pat.match("model.layers.0.weight"))
        self.assertFalse(layers_pat.match("vision_model.layers.0.weight"))

    def test_match_anywhere_true_searches_anywhere_unless_anchored(self):
        unanchored = LayerNamePattern("embed_tokens", match_anywhere=True)
        self.assertTrue(unanchored.match_anywhere)
        self.assertTrue(unanchored.match("embed_tokens.weight"))
        self.assertTrue(unanchored.match("model.embed_tokens.weight"))
        self.assertTrue(unanchored.match("model.language_model.embed_tokens.weight"))
        self.assertFalse(unanchored.match("model.layers.0.weight"))

        start_anchored = LayerNamePattern("^embed_tokens", match_anywhere=True)
        self.assertTrue(start_anchored.match("embed_tokens.weight"))
        self.assertFalse(start_anchored.match("model.embed_tokens.weight"))

        end_anchored = LayerNamePattern(
            r"embed_tokens\.weight$[:3]", match_anywhere=True
        )
        self.assertEqual(end_anchored.range, (0, 3))
        self.assertTrue(end_anchored.match("model.embed_tokens.weight"))
        self.assertFalse(end_anchored.match("model.embed_tokens.weight.extra"))


class TestFreezeLayersExceptWildcardsAndEscapes(unittest.TestCase):
    """
    End-to-end tests for `freeze_layers_except` with escaped dots and wildcards.
    """

    def setUp(self):
        self.model = _MultiLayerTestModel()

    def test_default_prefix_match_does_not_unfreeze_nested_substring(self):
        freeze_layers_except(self.model, ["embed_tokens", "lm_head"])

        self.assertFalse(self.model.model.embed_tokens.weight.requires_grad)
        self.assertTrue(self.model.lm_head.weight.requires_grad)

    def test_match_anywhere_true_unfreezes_nested_submodules(self):
        freeze_layers_except(
            self.model, ["embed_tokens", "lm_head"], match_anywhere=True
        )

        self.assertTrue(self.model.model.embed_tokens.weight.requires_grad)
        self.assertTrue(self.model.lm_head.weight.requires_grad)
        self.assertFalse(self.model.model.layers["0"].weight.requires_grad)
        self.assertFalse(self.model.model.vision_tower.weight.requires_grad)

    def test_match_anywhere_true_with_end_anchor_and_index_range_hook(self):
        freeze_layers_except(
            self.model, [r"embed_tokens.weight$[:3]"], match_anywhere=True
        )

        self.assertTrue(self.model.model.embed_tokens.weight.requires_grad)
        self.assertFalse(self.model.lm_head.weight.requires_grad)

        x = torch.tensor([ONE_TO_TEN], dtype=torch.float32)
        self.model.model.embed_tokens.weight.grad = None
        self.model.model.embed_tokens(x).sum().backward()

        expected = torch.tensor([ONE_TO_TEN] * 3 + [ZERO] * 7)
        torch.testing.assert_close(self.model.model.embed_tokens.weight.grad, expected)

    def test_escaped_dot_with_dot_star_unfreezes_only_layers_subtree(self):
        freeze_layers_except(self.model, [r"^model.layers\..*"])

        for idx in ("0", "1", "10"):
            self.assertTrue(self.model.model.layers[idx].weight.requires_grad)
            self.assertTrue(self.model.model.layers[idx].bias.requires_grad)

        self.assertFalse(self.model.model.layers_extra.weight.requires_grad)
        self.assertFalse(self.model.model.embed_tokens.weight.requires_grad)
        self.assertFalse(self.model.model.vision_tower.weight.requires_grad)
        self.assertFalse(self.model.lm_head.weight.requires_grad)

    def test_layer_1_does_not_match_layer_10_with_escaped_dot(self):
        freeze_layers_except(self.model, [r"^model.layers.1\..*$"])

        self.assertTrue(self.model.model.layers["1"].weight.requires_grad)
        self.assertTrue(self.model.model.layers["1"].bias.requires_grad)
        self.assertFalse(self.model.model.layers["0"].weight.requires_grad)
        self.assertFalse(self.model.model.layers["10"].weight.requires_grad)
        self.assertFalse(self.model.model.layers_extra.weight.requires_grad)

    def test_double_dot_star_weight_only(self):
        freeze_layers_except(self.model, [r"^model.layers..*.weight$"])

        for idx in ("0", "1", "10"):
            self.assertTrue(self.model.model.layers[idx].weight.requires_grad)
            self.assertFalse(self.model.model.layers[idx].bias.requires_grad)

        self.assertFalse(self.model.model.layers_extra.weight.requires_grad)
        self.assertFalse(self.model.lm_head.weight.requires_grad)

    def test_negative_lookahead_freezes_vision_tower_only(self):
        freeze_layers_except(self.model, [r"^(?!model.vision_tower).*$"])

        self.assertFalse(self.model.model.vision_tower.weight.requires_grad)
        self.assertFalse(self.model.model.vision_tower.bias.requires_grad)
        self.assertTrue(self.model.model.embed_tokens.weight.requires_grad)
        self.assertTrue(self.model.model.layers["0"].weight.requires_grad)
        self.assertTrue(self.model.lm_head.weight.requires_grad)

    def test_escaped_dots_with_index_range_hook(self):
        freeze_layers_except(self.model, [r"^model\.embed_tokens\.weight$[:3]"])

        self.assertTrue(self.model.model.embed_tokens.weight.requires_grad)
        self.assertFalse(self.model.lm_head.weight.requires_grad)

        x = torch.tensor([ONE_TO_TEN], dtype=torch.float32)
        self.model.model.embed_tokens.weight.grad = None
        self.model.model.embed_tokens(x).sum().backward()

        expected = torch.tensor([ONE_TO_TEN] * 3 + [ZERO] * 7)
        torch.testing.assert_close(self.model.model.embed_tokens.weight.grad, expected)

    def _setup_from_config(self, **options):
        cfg = validate_config(
            DictDefault(
                {
                    "base_model": "HuggingFaceTB/SmolLM2-135M",
                    "datasets": [
                        {"path": "mhenrichsen/alpaca_2k_test", "type": "alpaca"}
                    ],
                    "learning_rate": 1e-5,
                    "micro_batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    "unfrozen_parameters": ["layers.1."],
                    **options,
                }
            )
        )
        self.model.config = PretrainedConfig()
        with (
            patch("axolotl.train.load_tokenizer"),
            patch("axolotl.train.TELEMETRY_MANAGER"),
            patch("axolotl.train.ModelLoader") as loader,
        ):
            loader.return_value.load.return_value = (self.model, None)
            setup_model_and_tokenizer(cfg)

    def test_match_anywhere_from_config(self):
        self._setup_from_config(unfrozen_parameters_match_anywhere=True)

        self.assertTrue(self.model.model.layers["1"].weight.requires_grad)
        self.assertFalse(self.model.model.layers["10"].weight.requires_grad)
        self.assertFalse(self.model.lm_head.weight.requires_grad)

    def test_config_matches_from_the_start_by_default(self):
        self._setup_from_config()

        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))


if __name__ == "__main__":
    unittest.main()
