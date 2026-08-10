# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Main block-sparse GQA attention for MiniMax M3 sparse layers.

The lightning indexer (``indexer.py``) selects the top-k KV blocks (written into
the shared ``layer.topk_indices_buffer``); this module holds the main attention
that attends only to those blocks: the paged K/V cache backend, its metadata +
builder, and the impl that reads the indexer's top-k from that buffer. The Triton
attend kernel lives here; the SM100 (MSA)
``build_k2q_csr`` + ``sparse_atten_func`` attend lives in
``nvidia/sparse_attention_msa.py``.

``MiniMaxM3SparseBackend`` and ``MiniMaxM3SparseMetadata`` are referenced by the
attention-backend registry (by dotted path) and by spec-decode, so they must
keep these names and stay in this module.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.minimax_m3.common.ops.sparse_attn import SPARSE_BLOCK_SIZE
from vllm.platforms import current_platform

# AMD/ROCm uses the gfx942/gfx950-optimized block-sparse kernels in amd.ops;
# every other platform uses the generic common.ops implementation.
if current_platform.is_rocm():
    from vllm.models.minimax_m3.amd.ops.sparse_attn import (
        minimax_m3_sparse_attn,
        minimax_m3_sparse_attn_decode,
    )
else:
    from vllm.models.minimax_m3.common.ops.sparse_attn import (
        minimax_m3_sparse_attn,
        minimax_m3_sparse_attn_decode,
    )
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import (
    get_kv_cache_layout,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import AttentionSpec, is_quantized_kv_cache

logger = init_logger(__name__)


class MiniMaxM3SparseBackend(AttentionBackend):
    """Block-sparse GQA backend for MiniMax M3 sparse attention layers."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    # bf16 or fp8 (e4m3/e5m2): the Triton kernels dequant fp8 before the dots.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @staticmethod
    def get_name() -> str:
        return "MINIMAX_M3_SPARSE"

    @staticmethod
    def get_impl_cls() -> type["MiniMaxM3SparseImpl"]:
        # Concrete impl chosen by select_main_impl_cls; base for introspection.
        return MiniMaxM3SparseImpl

    @staticmethod
    def get_builder_cls() -> type["MiniMaxM3SparseMetadataBuilder"]:
        return MiniMaxM3SparseMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        # Page size == sparse block size (one sparse block per KV page).
        return [128]

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (num_blocks, 2, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        # Permutation from get_kv_cache_shape to the actual memory layout.
        if include_num_layers_dimension:
            raise NotImplementedError  # no cross-layer KV blocks in M3
        cache_layout = get_kv_cache_layout()
        if cache_layout == "NHD":
            stride_order = (0, 1, 2, 3, 4)
        elif cache_layout == "HND":
            stride_order = (0, 1, 3, 2, 4)
        else:
            raise ValueError(f"Unknown cache layout format {cache_layout}.")
        return stride_order


@dataclass
class MiniMaxM3SparsePrefillMetadata:
    """Per-prefill state; ``cu_seqlens_k``/``total_kv_blocks`` feed the MSA CSR."""

    cu_seqlens_q: torch.Tensor  # [num_prefills + 1] int32, rebased to 0
    cu_seqlens_k: torch.Tensor  # [num_prefills + 1] int32, cumulative KV lengths
    seq_lens: torch.Tensor  # [num_prefills] int32, total KV lengths
    context_lens: torch.Tensor  # [num_prefills] int32 (cached/context tokens)
    block_table: torch.Tensor
    max_query_len: int
    max_seq_len: int
    total_kv_blocks: int


@dataclass
class MiniMaxM3SparseDecodeMetadata:
    """Per-decode state (cudagraph-safe). ``decode_query_len`` is the uniform
    per-request query length (1, or 1 + num_speculative_tokens)."""

    seq_lens: torch.Tensor  # [num_decodes] int32
    block_table: torch.Tensor
    decode_query_len: int


@dataclass
class MiniMaxM3SparseMetadata(AttentionMetadata):
    """Sparse-attention metadata, split into prefill and decode sub-metadata."""

    seq_lens: torch.Tensor
    max_seq_len: int
    slot_mapping: torch.Tensor

    num_actual_tokens: int  # total query tokens (decode-first batch)

    # Split counts (batch reordered decode-first).
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int

    prefill: MiniMaxM3SparsePrefillMetadata | None = None
    decode: MiniMaxM3SparseDecodeMetadata | None = None


class MiniMaxM3SparseMetadataBuilder(AttentionMetadataBuilder[MiniMaxM3SparseMetadata]):
    # Full cudagraphs for uniform decode batches, incl. spec-decode verify
    # batches with >1 query token/request.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    # Raised to 1 + num_speculative_tokens by _init_reorder_batch_threshold when
    # spec decode is on; must match the indexer builder so the splits agree.
    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        # Stable context-length buffer for decode cudagraph replays.
        self.context_len_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> MiniMaxM3SparseMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table = common_attn_metadata.block_table_tensor

        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.reorder_batch_threshold,
                require_uniform=True,
            )
        )
        assert num_decodes + num_prefills == num_reqs
        assert num_decode_tokens + num_prefill_tokens == num_tokens

        # Decode-first batch: context lengths into the stable cudagraph buffer.
        context_lens = self.context_len_buffer[:num_reqs]
        context_lens.copy_(
            common_attn_metadata.compute_num_computed_tokens(), non_blocking=True
        )

        prefill_metadata: MiniMaxM3SparsePrefillMetadata | None = None
        if num_prefills > 0:
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefill_seq_lens_cpu = seq_lens_cpu[num_decodes:]
            prefill_total_kv_blocks = (
                ((prefill_seq_lens_cpu + SPARSE_BLOCK_SIZE - 1) // SPARSE_BLOCK_SIZE)
                .sum()
                .item()
            )
            prefill_kv_lens = seq_lens[num_decodes:]
            prefill_cu_seqlens_k = torch.empty(
                num_prefills + 1, dtype=torch.int32, device=seq_lens.device
            )
            prefill_cu_seqlens_k[0] = 0
            torch.cumsum(prefill_kv_lens, dim=0, out=prefill_cu_seqlens_k[1:])
            prefill_metadata = MiniMaxM3SparsePrefillMetadata(
                cu_seqlens_q=(query_start_loc[num_decodes:] - num_decode_tokens).to(
                    torch.int32
                ),
                cu_seqlens_k=prefill_cu_seqlens_k,
                seq_lens=prefill_kv_lens,
                context_lens=context_lens[num_decodes:],
                block_table=block_table[num_decodes:],
                max_query_len=common_attn_metadata.max_query_len,
                max_seq_len=common_attn_metadata.max_seq_len,
                total_kv_blocks=prefill_total_kv_blocks,
            )

        decode_metadata: MiniMaxM3SparseDecodeMetadata | None = None
        if num_decodes > 0:
            qsl_cpu = common_attn_metadata.query_start_loc_cpu
            query_lens_cpu = qsl_cpu[1 : num_decodes + 1] - qsl_cpu[:num_decodes]
            decode_query_len = int(query_lens_cpu[0].item())
            assert decode_query_len > 0
            assert torch.all(
                (query_lens_cpu == decode_query_len) | (query_lens_cpu == 0)
            )
            assert num_decode_tokens == num_decodes * decode_query_len
            decode_metadata = MiniMaxM3SparseDecodeMetadata(
                seq_lens=seq_lens[:num_decodes],
                block_table=block_table[:num_decodes],
                decode_query_len=decode_query_len,
            )

        return MiniMaxM3SparseMetadata(
            seq_lens=seq_lens,
            max_seq_len=common_attn_metadata.max_seq_len,
            slot_mapping=common_attn_metadata.slot_mapping,
            num_actual_tokens=num_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            prefill=prefill_metadata,
            decode=decode_metadata,
        )


class MiniMaxM3SparseImpl(AttentionImplBase[MiniMaxM3SparseMetadata]):
    """Abstract base for block-sparse GQA over the indexer-selected blocks.

    Inherits ``AttentionImplBase`` for a custom forward signature (the layer
    pre-inserts K/V and runs the indexer, which writes the selected blocks into
    the shared ``layer.topk_indices_buffer``; the attend reads them back from
    there). The Triton and MSA subclasses each own a full ``forward`` -- no
    shared forward code.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        kv_cache_dtype: str = "auto",
        *,
        topk_blocks: int,
        sparse_block_size: int,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.use_fp8_kv = is_quantized_kv_cache(kv_cache_dtype)
        if "e5m2" in kv_cache_dtype:
            self.kv_cache_fp8_dtype = (
                torch.float8_e5m2fnuz
                if current_platform.is_fp8_fnuz()
                else torch.float8_e5m2
            )
        else:
            self.kv_cache_fp8_dtype = current_platform.fp8_dtype()
        # Sparse selection parameters (block_size == page size == SPARSE_BLOCK_SIZE).
        self.topk_blocks = topk_blocks
        self.block_size = sparse_block_size

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Attend the queries to the indexer-selected blocks. Per kernel.

        The indexer has already written the top-k block ids into
        ``layer.topk_indices_buffer`` (decode at ``[:, :nd]``, prefill at
        ``[:, nd:num_tokens]``); the attend reads them from there.
        """
        raise NotImplementedError


class MiniMaxM3SparseCuTeM128Impl(MiniMaxM3SparseImpl):
    """C6 CuTe M128 sparse prefill (VLLM_M3_CUTE_SPARSE_M128).

    Prefill = hand-written SM90 CuTe M=128 kernel (TMA + 3-WG warp-spec + fp8 wgmma;
    2 consumer WGs split M=128 into [0,64)/[64,128), 1 producer WG). TP4 per-rank
    M=128 (block_q=8 x gqa16). Decode = stock Triton split-K (unchanged).

    Requires the q-block top-k contract (VLLM_M3_QBLOCK_TOPK=1): the kernel reads
    ONE top-k row per q-block, which packs BLOCK_SIZE_Q=8 queries x gqa16 heads
    into a single M=128 wgmma tile. Also requires fp8_e4m3 KV cache (the kernel's
    QK/PV wgmma are fp8; it TORCH_CHECKs this).

    Coexists with the M64 CuTe impl: the select_main_impl_cls gate dispatches on
    block_size_q*gqa (==128 here vs ==64 for M64), so at most one fires per pod
    (VLLM_M3_QBLOCK_SIZE_Q is a single value: 8 for M128, 4 for M64).

    Any build/launch failure self-disables ONCE (loud) and falls back to the
    stock Triton attend -- a broken toolchain degrades, it does not crash serving.
    """

    _disabled = False
    _nq_logged = False   # ★nq bound 게이트 로그 1회용(M64 사본과 동일 — 수리 적용의 유일한 실측 증거)

    # ★2026-07-17: M64 사본(patch_cute_main.py)과 동일한 forward-scoped cu_seqblocks 캐시.
    #   두 사본이 갈라지면 M64↔M128 A/B가 커널이 아닌 래퍼 차이를 재는 무효 측정이 된다.
    #   (SGLang 원본 `_cublocks_cached` — 한 forward의 sparse layer 57개에서 값 동일.)
    _cub_cache = {"key": None, "val": None, "ref": None}

    @classmethod
    def _cu_seqblocks_cached(cls, cu_seqlens_q, bq, build):
        c = cls._cub_cache
        key = (cu_seqlens_q.data_ptr(), cu_seqlens_q.numel(), bq)
        if c["key"] != key:
            c["val"] = build(cu_seqlens_q, bq)
            c["key"] = key
            c["ref"] = cu_seqlens_q      # storage 고정(data_ptr 재사용 방지)
        return c["val"]

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return output  # profiling run; caches unbound
        main_md = attn_metadata[layer.layer_name]  # type: ignore[attr-defined]
        assert isinstance(main_md, MiniMaxM3SparseMetadata)

        nd = main_md.num_decode_tokens
        num_tokens = main_md.num_actual_tokens
        topk = layer.topk_indices_buffer  # type: ignore[attr-defined]
        assert topk is not None
        hd = self.head_size
        q = query[:num_tokens].view(-1, self.num_heads, hd)
        out = output[:num_tokens].view(-1, self.num_heads, hd)
        kv_cache = (
            kv_cache.view(self.kv_cache_fp8_dtype) if self.use_fp8_kv else kv_cache
        )

        # Decode [:nd]: stock Triton split-K (CuTe M128 is prefill-only).
        if main_md.num_decodes > 0:
            d = main_md.decode
            assert d is not None
            minimax_m3_sparse_attn_decode(
                q[:nd],
                kv_cache,
                topk[:, :nd, :],
                d.block_table,
                d.seq_lens,
                self.num_kv_heads,
                self.scale,
                out[:nd],
                d.decode_query_len,
            )

        # Prefill [nd:]: CuTe M128.
        if main_md.num_prefills > 0:
            p = main_md.prefill
            assert p is not None
            gqa = self.num_heads // self.num_kv_heads
            if not type(self)._disabled:
                try:
                    from vllm.models.minimax_m3.common.ops.cute_sparse_m128 import (
                        cute_sparse_prefill as _cute_m128_prefill,
                    )
                    from vllm.models.minimax_m3.common.ops.sparse_attn import (
                        _c6_cu_seqblocks,
                        _C6_QBLOCK_SIZE_Q,
                    )

                    cu_seqblocks_q = type(self)._cu_seqblocks_cached(
                        p.cu_seqlens_q, _C6_QBLOCK_SIZE_Q, _c6_cu_seqblocks
                    )
                    # topk rows are q-block-major; the kernel derives its own
                    # total_qblk from topk_idx.shape[1] (no host sync).
                    # ★2026-07-17: same grid over-launch bug as patch_cute_main.py -- vLLM's
                    #   topk_indices_buffer is a PERMANENT max-size buffer (shape[1]=65536), so
                    #   `topk.shape[1]` made grid.x ~13-43x too large (surplus CTAs run a full
                    #   gather+wgmma and are only discarded at the epilogue store guard => correct
                    #   output, silently ~66x slower). Fixed with the same sync-free tight bound.
                    #   M128 is OFF by default but this keeps the asset from being a landmine.
                    #   Rationale/measurements: see patch_cute_main.py (the M64 twin).
                    bq = _C6_QBLOCK_SIZE_Q
                    n_pre = num_tokens - nd
                    nq = min(nd + (n_pre + bq - 1) // bq + main_md.num_prefills, topk.shape[1])
                    if not type(self)._nq_logged:
                        type(self)._nq_logged = True
                        logger.info(
                            "[C6-CUTE-M128] nq bound: q-blocks=%d (prefill tokens=%d, reqs=%d, "
                            "bq=%d); buffer rows=%d. ★GATE: q-blocks must be ~1e3, NOT ~6e4 -- "
                            "if it is ~6e4 the nq fix is NOT applied and the kernel over-launches.",
                            nq - nd, n_pre, main_md.num_prefills, bq, topk.shape[1],
                        )
                    o = _cute_m128_prefill(
                        q[nd:],
                        kv_cache,
                        topk[:, nd:nq, :],
                        p.block_table,
                        p.cu_seqlens_q,
                        cu_seqblocks_q,
                        p.seq_lens,
                        p.context_lens,
                        self.scale,
                        gqa,
                    )
                    out[nd:].copy_(o)
                    return output
                except Exception as e:  # noqa: BLE001
                    type(self)._disabled = True
                    logger.error(
                        "[C6-CUTE-M128] DISABLED -- CuTe M128 prefill failed (%s: %s); "
                        "falling back to the stock Triton attend for the rest of "
                        "this process. Serving continues, the M128 kernel lever is OFF.",
                        type(e).__name__, e, exc_info=True,
                    )
            # fallback (or already disabled): stock Triton attend
            minimax_m3_sparse_attn(
                q[nd:],
                kv_cache,
                topk[:, nd:num_tokens, :],
                p.block_table,
                p.cu_seqlens_q,
                p.seq_lens,
                p.context_lens,
                p.max_query_len,
                self.num_kv_heads,
                self.scale,
                out[nd:],
            )
        return output


class MiniMaxM3SparseCuTeImpl(MiniMaxM3SparseImpl):
    """C6 CuTe M64 sparse prefill (VLLM_M3_CUTE_SPARSE).

    Prefill = hand-written SM90 CuTe M=64 kernel (TMA + warp-spec + fp8 wgmma).
    Decode  = stock Triton split-K (unchanged; q_len==1 has no q-block notion).

    Requires the q-block top-k contract (VLLM_M3_QBLOCK_TOPK=1): the kernel reads
    ONE top-k row per q-block, which is what lets it pack BLOCK_SIZE_Q queries x
    gqa heads into a single M=64 wgmma tile. Also requires an fp8_e4m3 KV cache
    (the kernel's QK/PV wgmma are fp8; it TORCH_CHECKs this).

    Any build/launch failure self-disables ONCE (loud) and falls back to the
    stock Triton attend -- a broken toolchain degrades, it does not crash serving.
    """

    _disabled = False
    _nq_logged = False   # ★nq bound 게이트 로그 1회용(2026-07-17 grid over-launch 수리)

    # ★2026-07-17 포팅 갭 수리 — forward-scoped cu_seqblocks 캐시.
    #   SGLang 원본 래퍼(cute_sparse_m64.py `_cublocks_cached`)는 이 값을 캐시한다:
    #   cu_seqblocks는 (cu_seqlens_q, block_q)의 순수 함수라 한 forward의 sparse layer
    #   57개 전부에서 동일 → 원본 주석 "clean hit 56/57 layers". 포팅본은 이 캐시를
    #   빠뜨려 레이어마다 재계산했다(D->H sync는 없으나 layer당 tiny-launch 4종 x 57).
    #   키잉은 원본과 동일한 규율: .item() 금지(D->H sync = S3가 없앤 바로 그것)라
    #   data_ptr()로 키를 잡고, **소스 텐서 참조를 함께 보관**해 storage가 해제된 뒤
    #   무관한 텐서가 같은 주소를 재사용하는 고전적 data_ptr-캐시 위험을 막는다.
    _cub_cache = {"key": None, "val": None, "ref": None}

    @classmethod
    def _cu_seqblocks_cached(cls, cu_seqlens_q, bq, build):
        c = cls._cub_cache
        key = (cu_seqlens_q.data_ptr(), cu_seqlens_q.numel(), bq)
        if c["key"] != key:
            c["val"] = build(cu_seqlens_q, bq)
            c["key"] = key
            c["ref"] = cu_seqlens_q      # storage 고정(data_ptr 재사용 방지)
        return c["val"]

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return output  # profiling run; caches unbound
        main_md = attn_metadata[layer.layer_name]  # type: ignore[attr-defined]
        assert isinstance(main_md, MiniMaxM3SparseMetadata)

        nd = main_md.num_decode_tokens
        num_tokens = main_md.num_actual_tokens
        topk = layer.topk_indices_buffer  # type: ignore[attr-defined]
        assert topk is not None
        hd = self.head_size
        q = query[:num_tokens].view(-1, self.num_heads, hd)
        out = output[:num_tokens].view(-1, self.num_heads, hd)
        kv_cache = (
            kv_cache.view(self.kv_cache_fp8_dtype) if self.use_fp8_kv else kv_cache
        )

        # Decode [:nd]: CuTe M64 reuse (C6 decode-cute main (VLLM_M3_DEC_CUTE) — prefill M64 reuse).
        # env VLLM_M3_DEC_CUTE=1 gates the CuTe decode path; adapter returns None
        # to fall through to stock Triton split-K (1순위 behaviour). The triton
        # call below is ALWAYS the assigner of out[:nd] on the fallback path.
        if main_md.num_decodes > 0:
            d = main_md.decode
            assert d is not None
            _dec_cute_used = False
            import os as _dec_os
            if (
                _dec_os.environ.get("VLLM_M3_DEC_CUTE", "0") == "1"
                and self.use_fp8_kv
                and self.head_size == 128
                and not type(self)._disabled
            ):
                try:
                    from vllm.models.minimax_m3.common.ops.cute_decode_main import (
                        try_forward_decode as _dec_cute,
                    )
                    _o = _dec_cute(
                        q[:nd],
                        kv_cache,
                        topk[:, :nd, :],
                        d.block_table,
                        d.seq_lens,
                        self.num_kv_heads,
                        self.scale,
                        d.decode_query_len,
                    )
                    if _o is not None:
                        out[:nd].copy_(_o)
                        _dec_cute_used = True
                        logger.info_once(
                            "[C6 decode-cute main (VLLM_M3_DEC_CUTE) — prefill M64 reuse] routed decode main through CuTe M64 "
                            "(prefill reuse, q_len=%d, nd=%d) ['C6 decode-cute main (VLLM_M3_DEC_CUTE) — prefill M64 reuse']",
                            d.decode_query_len, nd,
                        )
                except Exception as e:  # noqa: BLE001
                    type(self)._disabled = True
                    logger.error(
                        "[dec-cute] disabled -- CuTe M64 decode failed (%s: %s); "
                        "falling back to stock Triton decode for the rest of "
                        "this process. Serving continues, the decode lever is OFF.",
                        type(e).__name__, e, exc_info=True,
                    )
            if not _dec_cute_used:
                minimax_m3_sparse_attn_decode(
                    q[:nd],
                    kv_cache,
                    topk[:, :nd, :],
                    d.block_table,
                    d.seq_lens,
                    self.num_kv_heads,
                    self.scale,
                    out[:nd],
                    d.decode_query_len,
                )

        # Prefill [nd:]: CuTe M64.
        if main_md.num_prefills > 0:
            p = main_md.prefill
            assert p is not None
            gqa = self.num_heads // self.num_kv_heads
            if not type(self)._disabled:
                try:
                    from vllm.models.minimax_m3.common.ops.cute_sparse_m64 import (
                        cute_sparse_prefill,
                    )
                    from vllm.models.minimax_m3.common.ops.sparse_attn import (
                        _c6_cu_seqblocks,
                        _C6_QBLOCK_SIZE_Q,
                    )

                    cu_seqblocks_q = type(self)._cu_seqblocks_cached(
                        p.cu_seqlens_q, _C6_QBLOCK_SIZE_Q, _c6_cu_seqblocks
                    )
                    # topk rows are q-block-major; the kernel derives its own
                    # total_qblk from topk_idx.shape[1] (no host sync) --
                    #   .cu:1005 "total_qblk is topk_idx.size(1) (== cu_seqblocks[-1] BY CONTRACT)"
                    #   .cu:1007 total_qblk = topk_idx.size(1) ; :1101 dim3 grid(total_qblk, KVH, splits)
                    #
                    # ★★2026-07-17 FIX -- the contract was BROKEN and it cost ~66x in serving.
                    #   vLLM's topk_indices_buffer is a PERMANENT max-size buffer
                    #   ([H, max_num_batched_tokens=65536, topk], nvidia/model.py), NOT a per-forward
                    #   exact-size tensor like SGLang's. So `topk.shape[1]` == 65536, and slicing
                    #   `topk[:, nd:65536, :]` handed the kernel total_qblk ~= 65,300 when only
                    #   ~1.5-4.9k q-blocks are real => grid.x over-launched 13-43x.
                    #   The surplus CTAs do NOT die: msa_find_batch clamps to the last batch and
                    #   msa_count_real_topk counts stale/0 rows as valid, so each runs a FULL
                    #   gather + wgmma and only the epilogue store guard (q0+qo >= q_len) discards
                    #   the result => output stays CORRECT, no crash, silently ~66x slower.
                    #   Measured fallout (rps6, hit-aligned): TTFT 0.62s -> 40.83s, gen 0.26M ->
                    #   0.06M/min, KV 94.7%, preempt 38/min (queue -> KV saturation -> preemption
                    #   -> prefill recompute). The stock-triton arm of THIS SAME function slices
                    #   `topk[:, nd:num_tokens, :]` (bounded) -- that asymmetry was the tell.
                    #   ★SGLang's wrapper had a _ROWCHECK guard for exactly this; the port dropped it,
                    #   and SGLang's invariant (exact-size topk per forward) does not hold in vLLM.
                    #
                    # Tight host-side upper bound, no D->H sync (keeps the S3 pure-launch property):
                    #   sum_i ceil(q_len_i / bq) <= floor(n_pre/bq) + num_prefills
                    # This is definitionally the same formula the indexer uses to size the rows it
                    # writes (patch_qblock_topk.py: total_qblk_ub = (total_q+bq-1)//bq + batch), so
                    # we read exactly as many rows as the indexer wrote. The <= num_prefills (<=64)
                    # surplus rows are discarded harmlessly by the existing epilogue store guard.
                    bq = _C6_QBLOCK_SIZE_Q
                    n_pre = num_tokens - nd
                    nq = nd + (n_pre + bq - 1) // bq + main_md.num_prefills
                    nq = min(nq, topk.shape[1])
                    if not type(self)._nq_logged:
                        type(self)._nq_logged = True
                        logger.info(
                            "[C6-CUTE] nq bound: q-blocks=%d (prefill tokens=%d, reqs=%d, bq=%d); "
                            "buffer rows=%d. ★GATE: q-blocks must be ~1e3, NOT ~6e4 -- if it is "
                            "~6e4 the nq fix is NOT applied and the kernel over-launches 13-43x.",
                            nq - nd, n_pre, main_md.num_prefills, bq, topk.shape[1],
                        )
                    o = cute_sparse_prefill(
                        q[nd:],
                        kv_cache,
                        topk[:, nd:nq, :],
                        p.block_table,
                        p.cu_seqlens_q,
                        cu_seqblocks_q,
                        p.seq_lens,
                        p.context_lens,
                        self.scale,
                        gqa,
                    )
                    out[nd:].copy_(o)
                    return output
                except Exception as e:  # noqa: BLE001
                    type(self)._disabled = True
                    logger.error(
                        "[C6-CUTE] DISABLED -- CuTe M64 prefill failed (%s: %s); "
                        "falling back to the stock Triton attend for the rest of "
                        "this process. Serving continues, the kernel lever is OFF.",
                        type(e).__name__, e, exc_info=True,
                    )
            # fallback (or already disabled): stock Triton attend
            minimax_m3_sparse_attn(
                q[nd:],
                kv_cache,
                topk[:, nd:num_tokens, :],
                p.block_table,
                p.cu_seqlens_q,
                p.seq_lens,
                p.context_lens,
                p.max_query_len,
                self.num_kv_heads,
                self.scale,
                out[nd:],
            )
        return output


class MiniMaxM3SparseTritonImpl(MiniMaxM3SparseImpl):
    """Triton block-sparse attend (``minimax_m3_sparse_attn``) + Triton decode."""

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return output  # profiling run; caches unbound
        main_md = attn_metadata[layer.layer_name]  # type: ignore[attr-defined]
        assert isinstance(main_md, MiniMaxM3SparseMetadata)

        nd = main_md.num_decode_tokens
        num_tokens = main_md.num_actual_tokens
        # Indexer top-k from the shared buffer: decode [:, :nd], prefill [:, nd:].
        topk = layer.topk_indices_buffer  # type: ignore[attr-defined]
        assert topk is not None
        hd = self.head_size
        q = query[:num_tokens].view(-1, self.num_heads, hd)
        out = output[:num_tokens].view(-1, self.num_heads, hd)
        kv_cache = (
            kv_cache.view(self.kv_cache_fp8_dtype) if self.use_fp8_kv else kv_cache
        )

        # Decode [:nd]: split-K over the selected blocks (request-major chunks).
        if main_md.num_decodes > 0:
            d = main_md.decode
            assert d is not None
            minimax_m3_sparse_attn_decode(
                q[:nd],
                kv_cache,
                topk[:, :nd, :],
                d.block_table,
                d.seq_lens,
                self.num_kv_heads,
                self.scale,
                out[:nd],
                d.decode_query_len,
            )

        # Prefill [nd:]: cu_seqlens_q already rebased to 0.
        if main_md.num_prefills > 0:
            p = main_md.prefill
            assert p is not None
            minimax_m3_sparse_attn(
                q[nd:],
                kv_cache,
                topk[:, nd:num_tokens, :],
                p.block_table,
                p.cu_seqlens_q,
                p.seq_lens,
                p.context_lens,
                p.max_query_len,
                self.num_kv_heads,
                self.scale,
                out[nd:],
            )
        return output


def select_main_impl_cls(
    *,
    topk_blocks: int,
    kv_cache_dtype: str,
) -> type[MiniMaxM3SparseImpl]:
    """Pick the main attend impl off the main KV-cache dtype.

    Blackwell (SM100) uses the MSA attend for supported top-k block counts
    when the KV cache is BF16 or FP8 E4M3; non-Blackwell and FP8 E5M2 fall
    back to Triton. The MSA module is imported lazily so AMD/non-SM100 never
    import fmha_sm100.
    """
    # C6 CuTe M128 sparse prefill (VLLM_M3_CUTE_SPARSE_M128): SM90 + fp8 KV + q-block contract(block_q=8) + env -> CuTe M128 prefill.
    # ★M64 게이트보다 먼저 검사 — block_size_q*gqa==128 (M128) vs ==64 (M64) 로 상호배타.
    # VLLM_M3_QBLOCK_SIZE_Q=8 이면 gqa16(TP4)에서 8*16=128 -> 본 게이트, =4 이면 4*16=64 -> M64 게이트.
    # 둘이 동시 참 불가(단일 env 값). 한 pod엔 둘 다 설치, env 로 하나만 발동.
    import os as _c6m128_os

    # ★F2(2026-07-18): M64/M128 상호배타 + M128 size 계약을 코드로 강제(문서만 주장하던 것 → loud fail).
    #   문서/yaml은 "block_size_q 단일 env라 동시 참 불가"라 주장하나 코드 게이트엔 강제가 없었다.
    #   config 실수(두 arm 동시 ON·M128인데 QBLOCK_SIZE_Q!=8)는 조용히 잘못된 M-pack을 고르거나
    #   fallback crash로 이어지므로, 여기서 명시적으로 fail-fast 시킨다(gqa16=TP4 전제).
    _c6_m128_on = _c6m128_os.environ.get("VLLM_M3_CUTE_SPARSE_M128", "0") == "1"
    _c6_m64_on = _c6m128_os.environ.get("VLLM_M3_CUTE_SPARSE", "0") == "1"
    if _c6_m128_on and _c6_m64_on:
        raise ValueError(
            "[C6-CUTE] VLLM_M3_CUTE_SPARSE(M64) and VLLM_M3_CUTE_SPARSE_M128 are BOTH set -- "
            "the two CuTe arms are mutually exclusive (one pod runs one arm). Unset one."
        )
    if _c6_m128_on and _c6m128_os.environ.get("VLLM_M3_QBLOCK_SIZE_Q") != "8":
        raise ValueError(
            "[C6-CUTE-M128] VLLM_M3_CUTE_SPARSE_M128=1 requires VLLM_M3_QBLOCK_SIZE_Q=8 "
            "(block_q=8 x gqa16[TP4] = M=128); got VLLM_M3_QBLOCK_SIZE_Q="
            + repr(_c6m128_os.environ.get("VLLM_M3_QBLOCK_SIZE_Q"))
            + " -- misconfigured M128 arm, fix the env."
        )

    if (
        _c6m128_os.environ.get("VLLM_M3_CUTE_SPARSE_M128", "0") == "1"
        and _c6m128_os.environ.get("VLLM_M3_QBLOCK_TOPK", "0") == "1"
        and current_platform.is_cuda()
        and current_platform.is_device_capability(90)
        and topk_blocks in (4, 8, 16, 32)
        and is_quantized_kv_cache(kv_cache_dtype)
        and kv_cache_dtype != "fp8_e5m2"
    ):
        logger.info_once(
            "MiniMax M3 sparse attention selected CuTe M128 prefill + Triton decode "
            "(kv_cache_dtype=%s, topk_blocks=%s) [C6 CuTe M128 sparse prefill (VLLM_M3_CUTE_SPARSE_M128)]",
            kv_cache_dtype,
            topk_blocks,
        )
        return MiniMaxM3SparseCuTeM128Impl

    # C6 CuTe M64 sparse prefill (VLLM_M3_CUTE_SPARSE): SM90 + fp8 KV + q-block contract + env -> CuTe M64 prefill.
    # All four are required: the kernel is fp8-wgmma (needs an fp8 KV cache) and
    # M=64-packed (needs one top-k row per q-block, i.e. the v10 wire ON).
    # Checked BEFORE the SM100/MSA branch; on SM90 use_msa is False anyway, so the
    # stock behaviour for every other platform is untouched.
    import os as _c6_os

    if (
        _c6_os.environ.get("VLLM_M3_CUTE_SPARSE", "0") == "1"
        and _c6_os.environ.get("VLLM_M3_QBLOCK_TOPK", "0") == "1"
        and current_platform.is_cuda()
        and current_platform.is_device_capability(90)
        and topk_blocks in (4, 8, 16, 32)
        and is_quantized_kv_cache(kv_cache_dtype)
        and kv_cache_dtype != "fp8_e5m2"
    ):
        logger.info_once(
            "MiniMax M3 sparse attention selected CuTe M64 prefill + Triton decode "
            "(kv_cache_dtype=%s, topk_blocks=%s) [C6 CuTe M64 sparse prefill (VLLM_M3_CUTE_SPARSE)]",
            kv_cache_dtype,
            topk_blocks,
        )
        return MiniMaxM3SparseCuTeImpl

    use_msa = (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and topk_blocks in (4, 8, 16, 32)
        and kv_cache_dtype != "fp8_e5m2"
    )
    selected = "MSA" if use_msa else "Triton"
    logger.info_once(
        "MiniMax M3 sparse attention selected %s (kv_cache_dtype=%s, topk_blocks=%s)",
        selected,
        kv_cache_dtype,
        topk_blocks,
    )
    if use_msa:
        from vllm.models.minimax_m3.nvidia.sparse_attention_msa import (
            MiniMaxM3SparseMSAImpl,
        )

        return MiniMaxM3SparseMSAImpl
    return MiniMaxM3SparseTritonImpl
