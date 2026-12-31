"""Verify supervision, residual calibration and weight loading contracts."""

import pytest
import torch

from taknet.losses import (
    dilate_binary_mask,
    lgd_auxiliary_loss,
    lgd_localization_loss,
    segmentation_loss,
)
from taknet.modeling import build_model
from taknet.models.taknet import (
    DilatedSpatialResidualCalibration,
    DualModalAdaptiveFusion,
    FullScaleContextAggregation,
    LGDFeatureGate,
    ModalityContextResidualCalibration,
)


def test_ignored_pixels_have_zero_gradient():
    logits = torch.zeros((1, 2, 2, 2), requires_grad=True)
    labels = torch.tensor([[[0, 1], [255, 1]]])
    segmentation_loss(logits, labels, 2).backward()
    assert torch.count_nonzero(logits.grad[0, :, 1, 0]) == 0
    assert torch.count_nonzero(logits.grad[0, :, 0, 0]) == 2


def test_all_ignored_loss_is_differentiable_zero():
    logits = torch.randn((1, 2, 4, 4), requires_grad=True)
    labels = torch.full((1, 4, 4), 255)
    loss = segmentation_loss(logits, labels, 2)
    loss += lgd_localization_loss([logits[:, :1]], labels, 1)
    loss += lgd_auxiliary_loss([logits[:, :1]], labels)
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(logits.grad) == 0


def test_localization_target_dilation():
    mask = torch.zeros(1, 1, 5, 5)
    mask[:, :, 2, 2] = 1
    torch.testing.assert_close(dilate_binary_mask(mask, 0), mask)
    dilated = dilate_binary_mask(mask, 1)
    assert dilated.sum() == 9
    assert dilated[0, 0, 1:4, 1:4].all()


def test_daf_identity_projections_and_complementary_weights():
    x = torch.randn(1, 16, 8, 8)
    torch.testing.assert_close(DualModalAdaptiveFusion(16)(x, x), 2 * x)


def test_residual_gates_preserve_input_at_zero_gain():
    x = torch.randn(1, 64, 8, 8)
    torch.testing.assert_close(ModalityContextResidualCalibration(64)(x), x)
    torch.testing.assert_close(LGDFeatureGate(64)(x, torch.rand(1, 1, 4, 4)), x)
    dsrc = DilatedSpatialResidualCalibration(64, init_gamma=0)
    assert [branch[0].dilation for branch in dsrc.branches] == [(1, 1), (2, 2), (4, 4)]
    assert all(branch[0].out_channels == 16 for branch in dsrc.branches)
    torch.testing.assert_close(dsrc(x), x)


def test_full_scale_context_keeps_level_shapes():
    module = FullScaleContextAggregation([16, 8], out_channels=4)
    levels = [torch.rand(1, 16, 3, 3), torch.rand(1, 8, 6, 6)]
    assert [x.shape for x in module(levels)] == [x.shape for x in levels]
    with pytest.raises(ValueError):
        module(levels[:1])


def test_missing_pretrained_weights(experiment):
    with pytest.raises(FileNotFoundError, match="missing.npz"):
        build_model(experiment, torch.device("cpu"))
