"""C6 v11 — vLLM CuTe M64 sparse-prefill backend (SM90 H200).

`msa_cute_prefill_m64_vllm.cu` 를 빌드/캐시하고 pure-launch forward 를 제공한다.
`common/ops/cute_sparse_m64.py` 로 설치되며 `.cu` 는 같은 디렉토리에 둔다.

★SGLang 원본 wrapper 대비 대폭 단순: S3 vLLM 포팅에서 `.cu` 가 blk_batch/blk_inseq/
  real_topk 를 **on-device 유도**(cu_seqblocks 이진탐색 + topk row scan)로 바꿔 시그니처에서
  뺐다. 그래서 여기엔 build_block_map 자체가 없다 = **per-layer host tax 0**
  (R13 교훈: `int(cu_seqblocks[-1])` D->H sync 가 57 layer × forward 마다 걸려 커널 이득을
  뒤집었다 — [[project_cute_m64_serving_loss_is_wrapper_sync_not_kernel]]).
  이 wrapper 가 만지는 host 값은 전부 tensor.shape (순수 python int·sync 아님).

★TP 변형: M=64 = BQ × per-rank gqa.
  TP8: heads8/kv1 -> gqa8  -> BQ=8 (macro-free default)
  TP4: heads16/kv1 -> gqa16 -> BQ=4 (-DMSA_HEADS=16 -DMSA_BQ=4)   ← 라이브
  build_ext(g=per_rank_q_heads) 가 G별로 별도 ext 를 캐시한다.

★실패 정책: 빌드/런치 예외는 **1회 loud 로그 + self-disable** → impl 이 stock triton 으로
  폴백(서빙 무중단). 깨진 툴체인이 서비스를 죽이지 않는다.
  ⚠️ 단 self-disable 은 **조용한 no-op 이 아니다** — 로그 문자열로 반드시 grep 할 것
  ([[reference_triton_wire_envgate_is_not_compile_gate]]: 설치 ≠ 발동).
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_CU = os.path.join(HERE, "msa_cute_prefill_m64_vllm.cu")

# per-rank q-head group G -> build variant
_TP_VARIANTS = {
    8: {"heads": 8, "bq": 8, "name": "msa_cute_prefill_m64_vllm"},
    16: {"heads": 16, "bq": 4, "name": "msa_cute_prefill_m64_vllm_g16"},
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


def build_ext(verbose=False, g=8):
    """Build (or fetch cached) the ext for per-rank q-head group G."""
    if g in _EXT:
        return _EXT[g]
    v = _TP_VARIANTS.get(g)
    if v is None:
        raise RuntimeError(
            f"cute m64: unsupported per-rank q-head group G={g} "
            f"(supported {sorted(_TP_VARIANTS)}: TP8->8, TP4->16)"
        )
    from torch.utils.cpp_extension import load

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    incs = find_cutlass_include()
    logger.info(
        "[cute_sparse_m64] building %s (G=%d heads=%d bq=%d) includes=%s",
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
    if g != 8:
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
        "[cute_sparse_m64] build ok %s q_tma=%s smem_bytes=%s",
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
    g,               # per-rank q heads (=gqa, since KVH==1)
):
    """Pure launch. Every host value here is a tensor .shape (no device sync)."""
    ext = build_ext(g=g)
    return ext.forward(
        q, kv_cache, topk_idx, block_table,
        cu_seqlens_q, cu_seqblocks_q, seq_lens, prefix_lens,
        float(sm_scale),
    )
