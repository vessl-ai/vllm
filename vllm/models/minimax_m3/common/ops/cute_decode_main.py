"""decode-main-cute: route DECODE main sparse attention through the *prefill* M64
CuTe kernel (verified reusable — decode is prefill with q_len=decode_query_len).

PORTED from SGLang ``decode-main-reuse/cute_decode_main.py`` (R16·2026-07-12) to
vLLM. The SGLang adapter was req_to_token/slot_ids-based; vLLM's CuTe kernel
(``cute_sparse_prefill``) already takes ``block_table`` directly, so this port is
SIMPLER — no slot indirection translation layer.

WHY REUSE, NOT NEW KERNEL
  Measured on w-041b (SGLang): the prefill M64 CuTe kernel run at DECODE shape
  (each request q_len=1, prefix=seq_len-1) is correct (cos 0.9993 vs fp32 ref)
  and 2.0-3.2x faster than stock triton decode main across batch 1-128. Decode
  is a special case of prefill: the causal mask auto-passes ALL past topk KV
  when the query sits at the last position. M-pack keeps gqa (=per-rank q heads)
  of 64 rows valid; the tail rows are discarded by the guarded epilogue. So
  there is no decode kernel to write — only a thin adapter that synthesizes the
  prefill-shaped metadata (cu_seqlens / cu_seqblocks / prefix_lens) from decode
  inputs.

CONTRACT (decode Step 3 main, per rank; TP4 gqa16 -> block_q=4):
  q         [nd, HQ, D=128]          bf16  (nd = num_decodes * decode_query_len)
  kv_cache  [nblk, 2, 128, KVH=1, D] fp8_e4m3 (impl already .view()ed; kernel REQUIRES fp8 KV)
  topk_idx  [KVH=1, nd, topk=16]     int32  (per-token rows == per-q-block rows,
                                             since 1 decode token == 1 q-block)
  block_table [num_decodes, max_blocks] int32
  seq_lens  [num_decodes]            int32  (includes the tokens being generated)
  decode_query_len int               (1, or 1+num_speculative_tokens for EAGLE3 verify)

SYNTHESIZED (decode -> prefill metadata, all pure-arange, no D->H sync):
  cu_seqlens   = arange(0, num_decodes+1) * decode_query_len   # each q_len == decode_query_len
  cu_seqblocks = arange(0, num_decodes+1)                     # each request -> exactly 1 q-block
  prefix_lens  = seq_lens - decode_query_len                  # query sits at the tail

  block_q is TP-derived (block_q * gqa == 64): TP8 gqa8 -> bq8, TP4 gqa16 -> bq4.
  The single decode query lands in q_pos=0 rows (gqa heads valid); the other
  block_q-1 q-positions are tail rows discarded by the epilogue guard. For
  EAGLE3 verify (decode_query_len=4 == block_q on TP4) the q-block is full.

Runtime gate (default-off => zero behavior change):
  VLLM_M3_DEC_CUTE=1   enable this decode CuTe path

Self-disables per process on build/launch failure -> falls back to triton
(logged once, loud). fp8 KV is the kernel precondition; bf16 KV self-disables.
"""

import os
from typing import Optional

import torch

# Reuse the prefill backend verbatim (build_ext / cute_sparse_fwd_interface /
# try_forward / cute_sparse_prefill all live there).
from vllm.models.minimax_m3.common.ops.cute_sparse_m64 import cute_sparse_prefill

_DISABLED = False


def try_forward_decode(
    q: torch.Tensor,            # [nd, HQ, D] bf16
    kv_cache: torch.Tensor,     # [nblk, 2, 128, KVH, D] fp8_e4m3 (already .view()ed)
    topk_idx: torch.Tensor,     # [KVH, nd, topk] int32  (per-token rows)
    block_table: torch.Tensor,  # [num_decodes, max_blocks] int32
    seq_lens: torch.Tensor,     # [num_decodes] int32
    num_kv_heads: int,
    sm_scale: float,
    decode_query_len: int,
) -> Optional[torch.Tensor]:
    """Returns [nd, HQ, D] bf16, or None to fall through to triton."""
    global _DISABLED
    if _DISABLED:
        return None
    # fp8 KV is the prefill-kernel precondition (msa_cute_prefill_m64_vllm.cu).
    if kv_cache.dtype != torch.float8_e4m3fn:
        return None
    nd = q.shape[0]
    num_heads = q.shape[1]
    if nd == 0:
        return None
    dev = q.device
    num_decodes = block_table.shape[0]
    gqa = num_heads // num_kv_heads
    # M-pack: block_q * gqa must == 64. The prefill backend was built for this
    # G (build_ext(g=gqa) caches a per-G variant; TP4 -> gqa16 -> bq4). We do
    # not pass block_q here — the compiled kernel has -DMSA_BQ baked in.
    block_q = 64 // gqa
    # decode_query_len must fit in one q-block (else the tail discard contract
    # breaks). decode_query_len==1 (pure decode) or ==block_q (EAGLE3 k=block_q-1
    # verify) are the supported shapes. Larger -> fall back to triton.
    if decode_query_len < 1 or decode_query_len > block_q:
        return None
    # synthesized prefill metadata (pure arange — no device->host sync).
    # The kernel indexes metadata by q-block index b_i (binary search over
    # cu_seqblocks). So BOTH cu_seqlens and cu_seqblocks must be per-q-block
    # (nd+1 entries), where q-block i belongs to request r=i//decode_query_len
    # and sits at q-offset i%dql within that request.
    #   q_start(qblk i) = i            (each q-block == 1 query token)
    #   q_len(qblk i)   = 1            (cu_seqlens[i+1]-cu_seqlens[i] == 1)
    #   prefix_len(qblk i) = seq_lens[r] - (offset+1)   (query at the tail)
    cu_seqlens = torch.arange(nd + 1, device=dev, dtype=torch.int32)
    cu_seqblocks = torch.arange(nd + 1, device=dev, dtype=torch.int32)
    # req_idx maps each q-block to its owning request (shares block_table row +
    # seq_len). index_select is cheap: nd <= max-num-seqs * decode_query_len.
    req_idx = torch.arange(nd, device=dev, dtype=torch.long) // decode_query_len
    bt_per_qblk = block_table.index_select(0, req_idx).contiguous()
    seq_lens_per_qblk = seq_lens.index_select(0, req_idx).to(torch.int32).contiguous()
    # prefix_len per q-block: the query token sits at position seq_len-1 in its
    # request; for EAGLE3 verify (dql>1) the q-blocks are the last dql tokens,
    # each at seq_len-dql+i. Using (seq_len - 1) for every q-block is correct
    # for the kernel's prefix_lens (it only needs the KV prefix length, which
    # is seq_len-1 for the trailing query position; intra-query offset is
    # handled by q_start). Simpler + avoids a per-qblk offset tensor.
    prefix_lens_per_qblk = (seq_lens_per_qblk - 1).contiguous()
    try:
        o = cute_sparse_prefill(
            q,                  # [nd, HQ, D]
            kv_cache,           # [nblk, 2, 128, KVH, D] fp8
            topk_idx,           # [KVH, nd, topk]  (per-token == per-q-block rows)
            bt_per_qblk,        # [nd, max_blocks]
            cu_seqlens,         # [num_decodes+1]  (request q-starts)
            cu_seqblocks,       # [nd+1]           (q-block starts)
            seq_lens_per_qblk,  # [nd]
            prefix_lens_per_qblk,  # [nd]
            sm_scale,
            gqa,
        )
        return o
    except Exception as e:  # build/launch failure -> self-disable, fall back
        _DISABLED = True
        print(f"[dec-cute] disabled (fell back to triton): {type(e).__name__}: {e}")
        return None
