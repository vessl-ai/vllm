"""C6 vLLM CuTe M128 sparse-prefill backend (SM90 H200, TP4 per-rank M=128).

`msa_cute_prefill_m128_vllm.cu` 를 빌드/캐시하고 pure-launch forward 를 제공한다.
`common/ops/cute_sparse_m128.py` 로 설치되며 `.cu` 는 같은 디렉토리에 둔다.

★M64 wrapper(cute_sparse_m64.py)와의 관계 — 상호배타 공존:
  두 백엔드 모두 common/ops/ 에 공존(파일명 분리). 한 pod 에선 env 로 하나만 발동:
    M64  = VLLM_M3_CUTE_SPARSE=1      + VLLM_M3_QBLOCK_SIZE_Q=4  (block_q=4 × gqa16 = 64)
    M128 = VLLM_M3_CUTE_SPARSE_M128=1 + VLLM_M3_QBLOCK_SIZE_Q=8  (block_q=8 × gqa16 = 128)
  게이트는 select_main_impl_cls 에서 block_size_q*gqa 값(64 vs 128)으로 분기하므로
  두 impl 이 동시에 선택되지 않는다.

★SGLang 원본 대비 단순화 (M64 vLLM 포팅 승계):
  .cu 가 blk_batch/blk_inseq/real_topk 를 **on-device 유도**(cu_seqblocks 이진탐색 +
  topk row scan)로 바꿔 시그니처에서 뺐다. 그래서 여기엔 build_block_map 자체가 없다
  = **per-layer host tax 0**([[project_cute_m64_serving_loss_is_wrapper_sync_not_kernel]]).
  이 wrapper 가 만지는 host 값은 전부 tensor.shape (순수 python int·sync 아님).

★TP 변형: M=128 = BQ × per-rank gqa. TP4 고정(HEADS=16/kv1 -> gqa16 -> BQ=8 -> M=128).
  build_ext(g=per_rank_q_heads) 가 G별로 별도 ext 쥐어 캐시한다(M64 와 동일한 dict 패턴).
  ★M128 은 G=16(TP4)만 지원 — G=8(TP8)은 M=64 전용(해당 셀은 M64 wire 가 잡음).

★실패 정책: 빌드/런치 예외는 **1회 loud 로그 + self-disable** → impl 이 stock triton 으로
  폴백(서빙 무중단). 깨진 툴체인이 서비스를 죽이지 않는다.
  ⚠️ 단 self-disable 은 **조용한 no-op 이 아니다** — 로그 문자열로 반드시 grep 할 것
  ([[reference_triton_wire_envgate_is_not_compile_gate]]: 설치 ≠ 발동).
  성공 = "[cute_sparse_m128] build ok" + "CuTe M128" impl 선택 로그
  실패 = "[C6-CUTE-M128] DISABLED"
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_CU = os.path.join(HERE, "msa_cute_prefill_m128_vllm.cu")

# per-rank q-head group G -> build variant. M128 = TP4 only (G=16, BQ=8, M=128).
# G=8 (TP8) is the M64 kernel's domain (M=64); we do not build it here.
_TP_VARIANTS = {
    16: {"heads": 16, "bq": 8, "name": "msa_cute_prefill_m128_vllm"},
}
_EXT: dict[int, object] = {}


def find_cutlass_include():
    cands = []
    env = os.environ.get("CUTLASS_INCLUDE")
    if env:
        cands.append(env)
    try:
        import flashinfer  # noqa: F401

        cands.append(
            os.path.join(os.path.dirname(flashinfer.__file__), "data", "cutlass", "include")
        )
    except Exception:  # noqa: BLE001
        pass
    cands.append("/usr/local/lib/python3.12/dist-packages/flashinfer/data/cutlass/include")
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "cute")):
            incs = [c]
            tools = os.path.join(os.path.dirname(c), "tools", "util", "include")
            if os.path.isdir(tools):
                incs.append(tools)
            return incs
    raise RuntimeError(f"CUTLASS include dir not found (tried {cands}); set CUTLASS_INCLUDE")


def build_ext(verbose=False, g=16):
    """Build (or fetch cached) the ext for per-rank q-head group G."""
    if g in _EXT:
        return _EXT[g]
    v = _TP_VARIANTS.get(g)
    if v is None:
        raise RuntimeError(
            f"cute m128: unsupported per-rank q-head group G={g} "
            f"(M128 supports G=16 only = TP4 per-rank gqa16; "
            f"G=8 is the M64 kernel's domain)."
        )
    from torch.utils.cpp_extension import load

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    incs = find_cutlass_include()
    logger.info(
        "[cute_sparse_m128] building %s (G=%d heads=%d bq=%d) includes=%s",
        v["name"], g, v["heads"], v["bq"], incs,
    )
    cflags = [
        "-O3",
        "-std=c++17",
        "-gencode=arch=compute_90a,code=sm_90a",  # wgmma/TMA require 90a
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-DNDEBUG",
    ] + [f"-I{p}" for p in incs]
    # M128 always compiles the G=16/BQ=8 variant (TP4); bake the macros so the
    # .cu's #ifndef defaults don't accidentally pick the wrong shape.
    cflags += [f"-DMSA_HEADS={v['heads']}", f"-DMSA_BQ={v['bq']}"]
    extra = os.environ.get("MSA_EXTRA_CFLAGS")
    if extra:
        cflags += extra.split()
    ext = load(
        name=v["name"],
        sources=[KERNEL_CU],
        extra_cuda_cflags=cflags,
        extra_ldflags=["-lcuda"],  # cuTensorMapEncodeTiled (driver API)
        verbose=verbose,
    )
    logger.info(
        "[cute_sparse_m128] build ok %s q_tma=%s smem_bytes=%s",
        v["name"], ext.q_tma, ext.smem_bytes,
    )
    _EXT[g] = ext
    return ext


def cute_sparse_prefill(
    q,               # [total_q, heads, 128] bf16
    kv_cache,        # [nblk, 2, 128, KVH, 128] fp8_e4m3 (impl already .view()ed)
    topk_idx,        # [KVH, total_qblk, topk] int32  (q-block rows!)
    block_table,     # [batch, max_blocks] int32
    cu_seqlens_q,    # [batch+1] int32
    cu_seqblocks_q,  # [batch+1] int32
    seq_lens,        # [batch] int32
    prefix_lens,     # [batch] int32
    sm_scale,
    g,               # per-rank q heads (=gqa, since KVH==1) — must be 16 for M128
):
    """Pure launch. Every host value here is a tensor .shape (no device sync)."""
    ext = build_ext(g=g)
    return ext.forward(
        q, kv_cache, topk_idx, block_table,
        cu_seqlens_q, cu_seqblocks_q, seq_lens, prefix_lens,
        float(sm_scale),
    )
