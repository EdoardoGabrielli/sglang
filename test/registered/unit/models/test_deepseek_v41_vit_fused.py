"""DeepSeek-V4.1 ViT: the DeepGEMM fused path against the plain-torch path."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.gemm.deepgemm_fused_linear import fused_linear_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="4-gpu-b200")

ARGS = SimpleNamespace(
    vision_dim=1024,
    vision_n_heads=16,
    vision_inter_dim=2816,
    vision_patch_size=14,
    vision_n_layers=3,
    vision_rope_theta=10000.0,
)


@unittest.skipUnless(
    torch.cuda.is_available()
    and fused_linear_supported(ARGS.vision_dim, ARGS.vision_inter_dim),
    "needs SM10x and a DeepGEMM build that exports deep_gemm.experimental",
)
class TestDeepseekV41ViTFused(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )
        from sglang.test.layer_ut_utils import init_single_process_dist

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        init_single_process_dist()

    def test_fused_tower_matches_torch_tower(self):
        """Each block's last linear applies the next block's norm1 and the last
        block applies the final norm, so every norm weight is distinct here."""
        import sglang.srt.models.deepseek_v41_vit as vit_module
        from sglang.srt.model_loader.utils import set_default_torch_dtype

        torch.manual_seed(0)
        with set_default_torch_dtype(torch.bfloat16):
            fused = vit_module.ViT(ARGS).cuda()
            with mock.patch.object(
                vit_module, "_use_fused_linears", return_value=False
            ):
                plain = vit_module.ViT(ARGS).cuda()
        self.assertTrue(fused.use_fused_linears)
        for name, param in fused.named_parameters():
            if "norm" in name:
                param.data.uniform_(0.5, 1.5)
            else:
                param.data.normal_(std=0.02)
        plain.load_state_dict(fused.state_dict())

        n_h, n_w = 12, 11
        patches = torch.randn(n_h * n_w, 3, 14, 14, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            actual = fused(patches, n_h, n_w).float()
            expected = plain(patches, n_h, n_w).float()
        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
        self.assertGreater(cosine.min().item(), 0.999)
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    unittest.main()
