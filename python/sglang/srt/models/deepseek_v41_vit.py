"""DeepSeek-V4.1 vision tower and aligner."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.rope import apply_rope_inplace
from sglang.kernels.ops.gemm import dual_gemm_swiglu, linear_add_rmsnorm
from sglang.kernels.ops.gemm.deepgemm_fused_linear import fused_linear_supported
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.vision import (
    STRIDED_QKV_BACKENDS,
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_cuda, print_info_once


def _use_fused_linears(args) -> bool:
    return (
        # The model is built with its dtype as the default dtype.
        torch.get_default_dtype() == torch.bfloat16
        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and fused_linear_supported(
            hidden_size=args.vision_dim, intermediate_size=args.vision_inter_dim
        )
        # On-policy RL must match the trainer's unfused BF16 rounding bit for bit.
        and get_exec().deterministic.rl_on_policy_target is None
    )


def _use_jit_rope() -> bool:
    return (
        is_cuda()
        and torch.get_default_dtype() in (torch.bfloat16, torch.float16)
        # On-policy RL must match the trainer's torch rotary rounding bit for bit.
        and get_exec().deterministic.rl_on_policy_target is None
    )


def _rms_norm(dim: int, weight_dtype: torch.dtype) -> RMSNorm:
    # The CUDA rmsnorm kernels do not take an fp32 weight with a bf16 input.
    return RMSNorm(
        dim,
        eps=1e-6,
        weight_dtype=weight_dtype,
        force_native=weight_dtype == torch.float32,
    )


@lru_cache(8)
def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


@lru_cache(8)
def get_vision_cos_sin_cache(n_h: int, n_w: int, dim: int, theta: float):
    """[n_h * n_w, 2 * dim] float32, cos then sin: the layout `apply_rope_inplace` reads."""
    cos, sin = get_vision_cos_sin(n_h, n_w, dim, theta)
    return torch.cat([cos, sin], dim=-1).squeeze(1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class PatchEmbed(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.proj = nn.Linear(3 * args.vision_patch_size**2, args.vision_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


def apply_vision_rotary(q, k, position_embeddings, x_shape):
    # The reference pairs the two halves of each head, with FP32 arithmetic.
    cos, sin = position_embeddings
    return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)


def apply_vision_rotary_inplace(q, k, position_embeddings, x_shape):
    # Same pairing and FP32 math as `apply_vision_rotary`; q and k may be strided views.
    cos_sin_cache, positions = position_embeddings
    apply_rope_inplace(q, k, cos_sin_cache, positions, is_neox=True)
    return q, k


class Attention(VisionAttention):
    def __init__(self, args, jit_rope: bool):
        super().__init__(
            embed_dim=args.vision_dim,
            num_heads=args.vision_n_heads,
            projection_size=args.vision_dim,
            use_qkv_parallel=True,
            use_data_parallel=True,
            customized_position_embedding_applier=(
                apply_vision_rotary_inplace if jit_rope else apply_vision_rotary
            ),
        )
        if jit_rope:
            # The in-place rotation leaves q, k and v as views of the QKV output, so
            # a backend that takes strided inputs needs no copies.
            self.pass_strided_qkv = self.qkv_backend_name in STRIDED_QKV_BACKENDS

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        metadata: VisionAttentionMetadata,
        apply_proj: bool = True,
    ) -> torch.Tensor:
        return (
            super()
            .forward(
                x,
                position_embeddings=rope,
                forward_metadata=metadata,
                apply_proj=apply_proj,
            )
            .squeeze(0)
        )


class MLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.w1 = nn.Linear(args.vision_dim, 2 * args.vision_inter_dim, bias=False)
        self.w2 = nn.Linear(args.vision_inter_dim, args.vision_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, args, norm_weight_dtype: torch.dtype, jit_rope: bool):
        super().__init__()
        self.norm1 = _rms_norm(args.vision_dim, norm_weight_dtype)
        self.attn = Attention(args, jit_rope=jit_rope)
        self.norm2 = _rms_norm(args.vision_dim, norm_weight_dtype)
        self.mlp = MLP(args)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope, metadata)
        return x + self.mlp(self.norm2(x))

    def forward_fused(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        metadata: VisionAttentionMetadata,
        next_norm_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Map this block's normed input to the next norm's output; updates ``residual`` in place."""
        x = self.attn(x, rope, metadata, apply_proj=False)
        x = linear_add_rmsnorm(
            x=x,
            weight=self.attn.proj.weight,
            bias=self.attn.proj.bias,
            norm_weight=self.norm2.weight,
            residual=residual,
        )
        x = dual_gemm_swiglu(x, self.mlp.w1.weight)
        return linear_add_rmsnorm(
            x=x,
            weight=self.mlp.w2.weight,
            bias=None,
            norm_weight=next_norm_weight,
            residual=residual,
        )


class ViT(nn.Module):
    """DeepSeek ViT: full bidirectional attention over one image with 2D RoPE."""

    def __init__(self, args):
        super().__init__()
        self.rope_dim = args.vision_dim // args.vision_n_heads // 2
        self.rope_theta = args.vision_rope_theta
        self.patch_embed = PatchEmbed(args)
        self.use_fused_linears = _use_fused_linears(args)
        if self.use_fused_linears:
            print_info_once("DeepSeek-V4.1 ViT uses the DeepGEMM fused linears.")
        self.use_jit_rope = _use_jit_rope()
        # The fused linears read BF16 norm weights, which is what the checkpoint stores.
        norm_weight_dtype = torch.bfloat16 if self.use_fused_linears else torch.float32
        self.blocks = nn.ModuleList(
            [
                Block(args, norm_weight_dtype, jit_rope=self.use_jit_rope)
                for _ in range(args.vision_n_layers)
            ]
        )
        self.norm = _rms_norm(args.vision_dim, norm_weight_dtype)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = self.patch_embed(patches)
        rope = self._rope_inputs(n_h, n_w, x.device)
        # Passing the known length avoids device-to-host length discovery per layer.
        metadata = prepare_vision_attention_metadata(
            torch.tensor([0, x.shape[0]], dtype=torch.int32),
            x.device,
            max_seqlen=x.shape[0],
        )
        if self.use_fused_linears:
            return self._forward_fused(x, rope, metadata)
        for block in self.blocks:
            x = block(x, rope, metadata)
        return self.norm(x)

    def _rope_inputs(
        self, n_h: int, n_w: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(cos_sin_cache, positions) for the JIT kernel, else (cos, sin)."""
        if self.use_jit_rope:
            cos_sin_cache = get_vision_cos_sin_cache(
                n_h, n_w, self.rope_dim, self.rope_theta
            ).to(device)
            positions = torch.arange(n_h * n_w, dtype=torch.int32, device=device)
            return cos_sin_cache, positions
        cos, sin = get_vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta)
        return cos.to(device), sin.to(device)

    def _forward_fused(
        self,
        residual: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        """Each block's last linear also applies the next norm, ending with ``self.norm``."""
        x = self.blocks[0].norm1(residual)
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            next_norm = self.blocks[i + 1].norm1 if i < last else self.norm
            x = block.forward_fused(x, residual, rope, metadata, next_norm.weight)
        return x


class Aligner(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio
        in_dim = args.vision_dim * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, args.dim)
        self.w2 = nn.Linear(args.dim, args.dim)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))
