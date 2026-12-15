from dataclasses import replace
from pathlib import Path

import pytest
import torch

from myvla.core.config import load_config
from myvla.core.model import Policy, action_loss


@pytest.mark.parametrize("suite", ["libero_spatial", "libero_all"])
def test_clip_posefm_gripcls_independent_gripper_gradients(suite):
    folder = Path(__file__).resolve().parents[1] / "configs" / suite
    base = load_config(folder / "train_cfg_clip_reg.yaml")
    plus = load_config(folder / "train_cfg_clip_posefm_gripcls.yaml")
    assert replace(plus.model, action_head="regression") == base.model
    assert plus.data == base.data
    assert plus.train.output_dir == f"outputs/train/{suite}_clip_posefm_gripcls"
    with pytest.raises(ValueError, match="binary gripper"):
        plus.for_dataset("metaworld")

    config = replace(plus.model, backend="tiny", hidden_dim=16, heads=2, layers=1,
                     image_size=16, dropout=0)
    head = Policy(config).head
    features = torch.randn(1, config.chunk_size, 16)
    prediction = head.predict_actions(features)
    assert prediction.shape == (1, config.chunk_size, 7)
    targets = torch.zeros_like(prediction)
    mask = torch.ones_like(prediction[..., 0])
    loss, _ = action_loss(prediction, targets, mask)
    loss.backward()
    assert head.output.weight.grad.abs().sum() > 0
    assert head.gripper_output[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        head.gripper_output[-1].bias.add_(1)
        changed = head.predict_actions(features)
    torch.testing.assert_close(changed[..., :6], prediction[..., :6])
    torch.testing.assert_close(changed[..., 6], prediction[..., 6] + 1)
