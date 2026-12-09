"""The grad-norm overrides must not walk the parameters on the default path."""

from unittest.mock import MagicMock, patch

import torch
from torch import nn
from transformers import Trainer

from axolotl.core.trainers.mixins import DistributedParallelMixin


class _Trainer(DistributedParallelMixin):
    def __init__(self, ep=False, offload=False):  # pylint: disable=super-init-not-called
        self.args = MagicMock(max_grad_norm=1.0)
        self.accelerator = MagicMock()
        self._ep = ep
        self._offload = offload

    def _expert_parallel_enabled(self):
        return self._ep

    def _cpu_offloaded(self):
        return self._offload

    def _global_mesh(self):
        return None


def test_default_path_hands_the_parameters_to_accelerate_unwalked():
    trainer = _Trainer()
    trainer.accelerator.clip_grad_norm_.return_value = torch.tensor(1.0)
    model = nn.Linear(2, 2)
    params = object()
    model.parameters = MagicMock(return_value=params)
    with patch.object(
        Trainer, "_get_grad_norm", side_effect=lambda _model, norm: norm + 1
    ):
        assert trainer._clip_grad_norm(model).item() == 1.0
        assert trainer._get_grad_norm(model).item() == 2.0
    assert trainer.accelerator.clip_grad_norm_.call_args_list == [
        ((params, 1.0),),
        ((params, float("inf")),),
    ]


def test_cpu_offload_path_still_walks_parameters():
    trainer = _Trainer(offload=True)
    trainer.accelerator.clip_grad_norm_.return_value = torch.tensor(1.0)
    model = nn.Linear(2, 2)
    with (
        patch.object(Trainer, "_get_grad_norm", return_value=torch.tensor(2.0)),
        patch(
            "axolotl.utils.gradient_clipping.has_cpu_offloaded_dtensor_gradients",
            return_value=False,
        ) as has_grads,
        patch(
            "axolotl.utils.gradient_clipping.has_cpu_offloaded_dtensor_parameters",
            return_value=False,
        ) as has_params,
    ):
        assert trainer._clip_grad_norm(model).item() == 1.0
        assert trainer._get_grad_norm(model).item() == 2.0
    has_grads.assert_called_once()
    has_params.assert_called_once()
