"""DeepSeek-V4.1 vision tower and aligner."""

import itertools
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.rope import apply_rope_inplace
from sglang.kernels.ops.gemm import dual_gemm_swiglu, linear_add_rmsnorm
from sglang.kernels.ops.gemm.deepgemm_fused_linear import fused_linear_supported
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.vision import (
    FLASHINFER_WORKSPACE_SIZE_BYTES,
    STRIDED_QKV_BACKENDS,
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_cuda, is_sm100_supported, print_info_once

# Measured on B300 with the whole tower: FA4 is as fast or faster up to about 10000
# patches per call (any single image), FlashInfer's cuDNN prefill up to 3% faster above.
_CUDNN_ATTENTION_MIN_PATCHES = 10000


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


def _use_cuda_kernels() -> bool:
    return (
        is_cuda()
        and torch.get_default_dtype() == torch.bfloat16
        # On-policy RL must match the trainer's torch rounding bit for bit.
        and get_exec().deterministic.rl_on_policy_target is None
    )


def _use_cudnn_attention(num_patches: int) -> bool:
    return num_patches >= _CUDNN_ATTENTION_MIN_PATCHES


def _max_packed_patches() -> int:
    deterministic = get_exec().deterministic
    if (
        deterministic.enable_deterministic_inference
        or deterministic.rl_on_policy_target is not None
    ):
        # GEMM kernel choice depends on the row count, so packing would make an
        # image's features depend on the other images in its batch.
        return 0
    # Arbitrary: about three and a half of the largest images (1024 LLM tokens,
    # 9216 patches); the MLP's 5632-wide input is then 0.37 GB.
    return 32768


def pack_images(seq_lens: list[int], max_patches: int) -> list[slice]:
    """Group consecutive images into runs of at most ``max_patches`` patches; an
    image above the limit runs alone."""
    packs, start, total = [], 0, 0
    for i, n in enumerate(seq_lens):
        if i > start and total + n > max_patches:
            packs.append(slice(start, i))
            start, total = i, 0
        total += n
    packs.append(slice(start, len(seq_lens)))
    return packs


def _rms_norm(dim: int, weight_dtype: torch.dtype) -> RMSNorm:
    # The CUDA rmsnorm kernels do not take an fp32 weight with a bf16 input.
    return RMSNorm(
        dim,
        eps=1e-6,
        weight_dtype=weight_dtype,
        force_native=weight_dtype == torch.float32,
    )


@lru_cache(4)
def get_axis_cos_sin(size: int, dim: int, theta: float, device: torch.device):
    """[size, dim] float32: cos then sin of one grid axis's dim // 2 frequencies."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.arange(size).unsqueeze(1).float() * inv_freq
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(device)


def get_vision_cos_sin_cache(
    grids: list[tuple[int, int]], dim: int, theta: float, device
):
    """[sum(n_h * n_w), 2 * dim] float32 for the images' patches in raster order:
    (cos_h, cos_w, sin_h, sin_w), each dim // 2 wide; `apply_rope_inplace` reads cos then sin.
    """
    # A power of two keeps the cached table count small across image sizes.
    size = 1 << (max(max(grid) for grid in grids) - 1).bit_length()
    table = get_axis_cos_sin(size, dim, theta, device)
    hw = torch.cat(
        [
            torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij"))
            .flatten(1)
            .t()
            for h, w in grids
        ]
    ).to(device, non_blocking=True)
    n = hw.shape[0]
    return table[hw].view(n, 2, 2, dim // 2).transpose(1, 2).reshape(n, 2 * dim)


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


class _Fa4OrCudnnAttention(nn.Module):
    """FA4 for small packs, else FlashInfer's cuDNN prefill as planned by ``ViT.forward``."""

    def __init__(self, fa4: nn.Module, cudnn_prefill):
        super().__init__()
        self.fa4 = fa4
        self.cudnn_prefill = cudnn_prefill

    def forward(self, q, k, v, **kwargs) -> torch.Tensor:
        if _use_cudnn_attention(q.shape[0]):
            return self.cudnn_prefill.run(q, k, v)
        return self.fa4(q, k, v, **kwargs)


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
    def __init__(self, args, cuda_kernels: bool):
        super().__init__()
        self.w1 = nn.Linear(args.vision_dim, 2 * args.vision_inter_dim, bias=False)
        self.w2 = nn.Linear(args.vision_inter_dim, args.vision_dim, bias=False)
        # Rounds once after the FP32 product, as the fused path does; the reference
        # also rounds silu(gate).
        self.act = SiluAndMul() if cuda_kernels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w1(x)
        if self.act is not None:
            return self.w2(self.act(x))
        gate, up = x.chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, args, norm_weight_dtype: torch.dtype, cuda_kernels: bool):
        super().__init__()
        self.norm1 = _rms_norm(args.vision_dim, norm_weight_dtype)
        self.attn = Attention(args, jit_rope=cuda_kernels)
        self.norm2 = _rms_norm(args.vision_dim, norm_weight_dtype)
        self.mlp = MLP(args, cuda_kernels=cuda_kernels)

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

    def forward_residual(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        metadata: VisionAttentionMetadata,
        next_norm: RMSNorm,
    ) -> torch.Tensor:
        """``forward_fused`` with plain linears: each norm adds the sublayer output into ``residual``."""
        x, residual = self.norm2(self.attn(x, rope, metadata), residual)
        return next_norm(self.mlp(x), residual)[0]


class ViT(nn.Module):
    """DeepSeek ViT: full bidirectional attention within each image, with 2D RoPE."""

    def __init__(self, args):
        super().__init__()
        self.num_heads = args.vision_n_heads
        self.head_dim = args.vision_dim // args.vision_n_heads
        self.rope_dim = self.head_dim // 2
        self.rope_theta = args.vision_rope_theta
        self.patch_embed = PatchEmbed(args)
        self.use_cuda_kernels = _use_cuda_kernels()
        self.use_fused_linears = self.use_cuda_kernels and _use_fused_linears(args)
        if self.use_fused_linears:
            print_info_once("DeepSeek-V4.1 ViT uses the DeepGEMM fused linears.")
        self.max_packed_patches = _max_packed_patches()
        # The kernels read BF16 norm weights, which is what the checkpoint stores.
        norm_weight_dtype = torch.bfloat16 if self.use_cuda_kernels else torch.float32
        self.blocks = nn.ModuleList(
            [
                Block(args, norm_weight_dtype, cuda_kernels=self.use_cuda_kernels)
                for _ in range(args.vision_n_layers)
            ]
        )
        self.norm = _rms_norm(args.vision_dim, norm_weight_dtype)
        self.cudnn_prefill = self._make_cudnn_prefill()

    def _make_cudnn_prefill(self):
        """One FlashInfer cuDNN ragged prefill shared by the blocks' FA4 backends, or None."""
        attn = self.blocks[0].attn
        if not (
            self.use_cuda_kernels
            and is_sm100_supported()
            and attn.qkv_backend_name == "fa4"
        ):
            return None
        from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

        workspace = torch.empty(
            FLASHINFER_WORKSPACE_SIZE_BYTES,
            dtype=torch.uint8,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        cudnn_prefill = BatchPrefillWithRaggedKVCacheWrapper(workspace, backend="cudnn")
        for block in self.blocks:
            block.attn.qkv_backend = _Fa4OrCudnnAttention(
                block.attn.qkv_backend, cudnn_prefill
            )
        return cudnn_prefill

    def forward(
        self, patches: torch.Tensor, grids: list[tuple[int, int]]
    ) -> torch.Tensor:
        """Encode the images packed in ``patches``; ``grids`` holds each one's (n_h, n_w)."""
        x = self.patch_embed(patches)
        rope = self._rope_inputs(grids, x.device)
        metadata = self._attention_metadata(grids, x.device)
        if self.use_cuda_kernels:
            return self._forward_residual(x, rope, metadata)
        for block in self.blocks:
            x = block(x, rope, metadata)
        return self.norm(x)

    def _attention_metadata(
        self, grids: list[tuple[int, int]], device: torch.device
    ) -> VisionAttentionMetadata:
        """cu_seqlens for the blocks; also plans the cuDNN prefill when this pack uses it."""
        seq_lens = [h * w for h, w in grids]
        cu_seqlens = torch.tensor(
            [0, *itertools.accumulate(seq_lens)], dtype=torch.int32
        )
        # Passing the known length avoids device-to-host length discovery per layer.
        metadata = prepare_vision_attention_metadata(
            cu_seqlens, device, max_seqlen=max(seq_lens)
        )
        if self.cudnn_prefill is not None and _use_cudnn_attention(sum(seq_lens)):
            self.cudnn_prefill.plan(
                metadata.cu_seqlens,
                metadata.cu_seqlens,
                num_qo_heads=self.num_heads,
                num_kv_heads=self.num_heads,
                head_dim_qk=self.head_dim,
                causal=False,
                q_data_type=torch.bfloat16,
                qo_indptr_cpu=cu_seqlens,
                kv_indptr_cpu=cu_seqlens,
            )
        return metadata

    def _rope_inputs(
        self, grids: list[tuple[int, int]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(cos_sin_cache, positions) for the JIT kernel, else (cos, sin)."""
        cos_sin_cache = get_vision_cos_sin_cache(
            grids, self.rope_dim, self.rope_theta, device
        )
        if self.use_cuda_kernels:
            positions = torch.arange(
                cos_sin_cache.shape[0], dtype=torch.int32, device=device
            )
            return cos_sin_cache, positions
        cos, sin = cos_sin_cache.unsqueeze(1).chunk(2, dim=-1)
        return cos, sin

    def _forward_residual(
        self,
        residual: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        """Each block ends with the next norm, the last with ``self.norm``."""
        x = self.blocks[0].norm1(residual)
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            next_norm = self.blocks[i + 1].norm1 if i < last else self.norm
            if self.use_fused_linears:
                x = block.forward_fused(x, residual, rope, metadata, next_norm.weight)
            else:
                x = block.forward_residual(x, residual, rope, metadata, next_norm)
        return x


class Aligner(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio
        in_dim = args.vision_dim * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, args.dim)
        self.w2 = nn.Linear(args.dim, args.dim)

    def forward(self, x: torch.Tensor, grids: list[tuple[int, int]]) -> torch.Tensor:
        """Map packed ViT outputs to one row per r x r patch block, image after image."""
        return self.w2(F.gelu(self.w1(self._downsample(x, grids))))

    def _downsample(
        self, x: torch.Tensor, grids: list[tuple[int, int]]
    ) -> torch.Tensor:
        """Zero-pad each grid to multiples of r and concatenate each block's patches
        channel-major (F.unfold's order), into a contiguous buffer: the GEMM falls back to
        an unaligned kernel on a transposed unfold whose row count is not a multiple of 8.
        """
        r = self.downsample_ratio
        blocks = [(-(-h // r), -(-w // r)) for h, w in grids]
        rows = x.new_empty(sum(bh * bw for bh, bw in blocks), x.shape[-1] * r * r)
        offset = 0
        for (h, w), (bh, bw), image in zip(
            grids, blocks, x.split([h * w for h, w in grids])
        ):
            image = image.view(h, w, -1)
            if h % r or w % r:
                image = F.pad(image, (0, 0, 0, -w % r, 0, -h % r))
            rows[offset : offset + bh * bw].view(bh, bw, -1, r, r).copy_(
                image.view(bh, r, bw, r, -1).permute(0, 2, 4, 1, 3)
            )
            offset += bh * bw
        return rows
