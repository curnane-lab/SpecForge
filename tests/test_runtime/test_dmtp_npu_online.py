import unittest

import torch
import yaml

from specforge.algorithms.objectives import build_objective_model
from specforge.inference.mtp_capture import FrozenMTPCapture
from specforge.modeling.draft.models import build_draft_model
from specforge.modeling.draft.mtp.qwen3_5 import Qwen3_5MTPDraftModel
from tests.test_algorithms.test_dmtp_objectives import _dual_anchor_dflash2_dmtp_draft
from tests.test_runtime.test_dmtp_frozen_capture import config as tiny_mtp_config


def npu_available():
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


class DMTPNPUOnlineTest(unittest.TestCase):
    def test_online_recipe_uses_ascend_safe_defaults(self):
        path = (
            "examples/configs/online/disaggregated/external/"
            "qwen3.6-27b-dmtp-npu.yaml"
        )
        with open(path) as stream:
            payload = yaml.safe_load(stream)
        self.assertEqual(
            payload["model"]["target_model_path"], "/weight/Qwen/Qwen3.6-27B"
        )
        self.assertEqual(payload["model"]["sglang_attention_backend"], "ascend")
        self.assertFalse(payload["model"]["use_liger_kernel"])
        self.assertEqual(payload["training"]["attention_backend"], "sdpa")
        self.assertEqual(payload["training"]["runtime"], "fsdp")
        self.assertFalse(payload["training"]["loss"]["fused"])
        self.assertEqual(payload["deployment"]["trainer"]["nproc_per_node"], 2)
        self.assertEqual(
            payload["deployment"]["disaggregated"]["receive_buffers"], "pageable"
        )
        self.assertEqual(
            payload["deployment"]["disaggregated"]["server_capture"], "plugin"
        )
        for key in ("control_dir", "consumer_state_dir"):
            self.assertTrue(
                payload["deployment"]["disaggregated"][key].startswith("/tmp/"),
                f"{key} must support hard-link based claim files on obsfs",
            )

    @unittest.skipUnless(npu_available(), "requires an Ascend NPU")
    def test_frozen_mtp_capture_prefix_equivalence(self):
        torch.manual_seed(19)
        model = Qwen3_5MTPDraftModel(tiny_mtp_config()).to(
            device="npu", dtype=torch.bfloat16
        )
        capture = FrozenMTPCapture(model)
        ids = torch.arange(1, 7, device="npu")
        target = torch.randn(6, 16, device="npu", dtype=torch.bfloat16)
        output = capture(ids, target)
        self.assertEqual(output.device.type, "npu")
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(output[0].abs().sum().item(), 0)
        for end in range(2, 7):
            torch.testing.assert_close(
                output[end - 1], capture(ids[:end], target[:end])[-1]
            )

    @unittest.skipUnless(npu_available(), "requires an Ascend NPU")
    def test_dflash2_mtp_objective_forward_backward(self):
        torch.manual_seed(3)
        draft = _dual_anchor_dflash2_dmtp_draft(block_size=5)
        model = build_draft_model(
            draft, backend="sdpa", device="npu", dtype=torch.bfloat16
        )
        runtime = build_objective_model(
            model,
            options={
                "num_anchors": 3,
                "selector_warmup_ratio": 0.0,
                "selector_ramp_ratio": 0.0,
            },
            loss={"fused": False},
        )
        seq_len = 12
        batch = {
            "input_ids": torch.arange(seq_len, device="npu").unsqueeze(0),
            "loss_mask": torch.ones((1, seq_len), device="npu", dtype=torch.long),
            "hidden_states": torch.randn(
                1, seq_len, 64, device="npu", dtype=torch.bfloat16
            ),
            "mtp_hidden_states": torch.randn(
                1, seq_len, 32, device="npu", dtype=torch.bfloat16
            ),
        }
        batch["loss_mask"][:, 0] = 0
        result = runtime(batch, step=0, total_steps=2)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        for name in (
            "mtp_fusion.up.weight",
            "candidate_selector.successor_codebook",
            "backbone.layers.0.attention_conv.kernel_projection.weight",
        ):
            grad = model.get_parameter(name).grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.abs().sum().item(), 0.0, name)


if __name__ == "__main__":
    unittest.main()
