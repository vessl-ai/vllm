// ============================================================================
// MSA-CUTE-M128 (fp8 PV, md5 8326b2d5): MiniMax-M3 prefill main sparse attention
// — vLLM PORT of the SGLang SM90 CuTe/CUDA kernel (TMA + warp-specialization +
// FULL-fp8 wgmma: QK fp8 SS + PV fp8 RS on smem-transposed V). 2 consumer WG,
// TP4 M=128.
//
// C6 vLLM port (2026-07-15) — 5 conversion points vs the SGLang M128 original
// (pattern follows the proven M64 vLLM port verbatim for all 5):
//   1. unified paged KV cache [num_blocks,2,128,KVH,D] fp8 (K=[:,0], V=[:,1])
//      + 4 element-strides, replacing separate k_cache/v_cache.
//   2. block_table [max_reqs, max_blocks] + bt_stride, replacing req_to_token
//      + slot_ids (slot = page*128 + pos%128, derived on-device in producer).
//   3. S3 on-device: real_topk/blk_batch/blk_inseq dropped; b_i/qblk_i/rk
//      derived in-kernel (binary search over cu_seqblocks + topk row scan) —
//      the wrapper is pure-launch (no per-layer host tensor build).
//   4. per-rank TP4 parameterization: HEADS=16, KVH=1, G=16, BQ=8, M=128
//      (was baked HEADS=64/KVH=4 full-model). grid.y=KVH=1.
//   5. pure-launch host forward signature (9 args); NO split-rk machinery
//      (M128 has no o_part/ml_part/merge kernel — single-launch, like the
//      SGLang M128 original).
//
// ★R12: bf16-PV base(bb0c758c·236TF)에 fp8 PV 전체스택(smem V-transpose +
//   bar_v_copied mbarrier[A1 NaN-fix] + midneg_oob hangfix) 이식 = 373-402 TFLOPS
//   (논문 294 초과). 3-WG NamedBarrier id 9/10 충돌 회피 위해 producer bar.sync 11.
//   아래 일부 주석에 "v1 keeps PV bf16" 등 bf16-PV 시절 서술 잔존(본문은 fp8 PV).
//
// Replaces tilelang rev8 (138.7 TFLOPS, cuTensorMap=0 / mbarrier=0 / PV bf16
// — tilelang 0.1.8 cannot lower TMA or warp-spec for gather kernels). This
// kernel hand-writes exactly the missing hardware pipeline of MSA paper §4.2
// (arXiv 2606.13392v2): TMA query copy, producer/consumer warp-specialization
// with mbarriers + setmaxnreg, fp8 QK GMMA. Target: close the 2x gap to the
// paper's 294 TFLOPS.
//
// v1 scope (correctness-first; see result.md):
//   * M3 dims: per-rank heads=16/kv=1 (G=16), head_dim=128, block_k=128,
//     topk<=16 (right -1 pad skipped via on-device rk count), block_q=8 ->
//     MMA-M=128. block_q=4 (M=64) NOT supported in v1 (the M64 port covers it).
//   * 3 warpgroups (384 threads):
//       WG0 = consumer, M rows [0,64)   (QK fp8 SS wgmma + softmax + PV)
//       WG1 = consumer, M rows [64,128) (fully independent — row split means
//             per-row online softmax needs NO cross-WG max/sum exchange)
//       WG2 = producer (paged block_table gather: K fp8 via cp.async.cg,
//             V fp8 raw cp.async; double-buffered; setmaxnreg 216/216/72
//             register donation)
//   * TMA (cuTensorMapEncodeTiled + cp.async.bulk.tensor.3d) loads the Q box
//     [q0:q0+8, kh*16:(kh+1)*16, 0:128] bf16 (affine -> TMA-eligible; OOB
//     rows zero-filled by TMA, tail rows discarded by the guarded store).
//     The topk KV gather is data-dependent -> structurally NOT TMA; it stays
//     cp.async (same verdict as the FlashMLA pipelined reference).
//   * QK = fp8 E4M3 SS wgmma (64x64x32, both operands K-major SW128 — same
//     verified layout as tilelang rev8 / block_sparse_mqa_fp8).
//     PV = fp8 E4M3 RS wgmma (64x128x32, TN — v2 increment ported from m64/A1).
//     A=P fp8 registers (permute_Cregs_fp8 + fp8 acc->A reinterpret); B=Vt,
//     physically transposed in smem by the producer via the FlashMLA PR#54 /
//     FA3 LDSM_T -> byte_perm -> STSM_N 64x64 tile transpose (NOT rev3's naive
//     21-TFLOPS transpose). The cross-thread V cp.async completion feeding the
//     LDSM is established by a bar_v_copied mbarrier (NAN-FIX A1), NOT
//     cp.async.wait_group (per-thread scope). k=32 doubles the bf16 k=16 PV
//     throughput. (v1 kept PV bf16 with B=V MN-major and no transpose.)
//   * online softmax, exp2 domain, single pass — exact under block-granular
//     topk (whole q-block shares its 16 blocks -> one CTA sees all KV of a
//     row sequentially; the paper's 2-phase split-K combine is only needed
//     for cross-CTA KV fan-out, which we don't do). Register-level port of
//     the donor kernel's online_softmax (sparse_mla_q8kv8_prefill_sm90).
//
// Reference donors (patterns lifted verbatim where possible):
//   _work/sglang-m3/python/sglang/jit_kernel/csrc/sparse_mla_q8kv8_prefill_sm90/
//     kernel.cuh   (barrier init / cp.async gather / softmax reg layout /
//                   get_AorC_row_idx / gemm_ss / gemm_rs / setmaxnreg 216/72)
//   flash-attention hopper utils (convert_layout_acc_Aregs / convert_type_out)
//   refs/sparse_mla_fwd_pipelined_v018.py (producer/consumer double-buffer
//                   choreography, phase-bit init trick)
//
// Build (torch cpp_extension, cellH: nvcc 12.9):
//   arch  : -gencode=arch=compute_90a,code=sm_90a   (wgmma/TMA need 90a!)
//   incl  : CUTLASS include dir (flashinfer vendored copy works)
//   link  : -lcuda (cuTensorMapEncodeTiled driver API)
// Compile-time switches (pass -D... to recover from env differences without
// waiting for a code round-trip):
//   [ANCHOR-A] MSA_GMMA_OLDNAMES : if `GMMA::MMA_64x...` does not resolve
//              (older CUTLASS), switches to `SM90_64x...` atom names.
//   [ANCHOR-B] MSA_Q_TMA=0       : replaces the TMA Q load with a plain
//              per-thread global load+convert (row-clamped) — use if the
//              cp.async.bulk.tensor PTX or descriptor encode misbehaves.
//   C6 vLLM: MSA_HEADS / MSA_BQ  : per-rank TP variant (default TP4 = 16/8).
// Expected SASS gates (cuobjdump -sass, see test_cute.py --mode sass):
//   QGMMA (fp8 wgmma) > 0, HGMMA (bf16 wgmma) > 0, LDGSTS (cp.async) > 0,
//   UTMALDG (TMA load) > 0 when MSA_Q_TMA=1.
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda.h>  // driver API: cuTensorMapEncodeTiled
#include <cuda_fp8.h>

#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>  // std::getenv / std::atoi (MSA_FP8_UNDO)

#ifndef MSA_Q_TMA
#define MSA_Q_TMA 1
#endif

using namespace cute;

using bf16 = cutlass::bfloat16_t;
using fp8 = cutlass::float_e4m3_t;
using transac_bar_t = cutlass::arch::ClusterTransactionBarrier;
using cutlass::arch::fence_barrier_init;
using cutlass::arch::fence_view_async_shared;
using cutlass::arch::NamedBarrier;

namespace msa {

// ---------------------------------------------------------------------------
// compile-time shape (M3 sparse prefill main — PER-RANK, M=128)
// ---------------------------------------------------------------------------
// C6 vLLM port: TP-parameterized M-pack (pattern from the M64 vLLM port). The
// M=128 tile is two 64-row wgmma operands (one per consumer WG); the (q_pos,
// head) decomposition of a row r is r/G (q_pos) and r%G (head), so the same
// tile serves any (BQ, G) with BQ*G==128. M3 per-rank on TP4:
//   TP4: HEADS=16 -> G=16, BQ=8 -> M = 8*16 = 128 (default; -DMSA_HEADS=16
//        -DMSA_BQ=8 — the wrapper compiles a distinct cached ext per G).
// The indexer samples one topk per BQ-query block (sample_interval=BQ), i.e.
// block_size_q=BQ, so gate arithmetic block_size_q*gqa==128 fires.
#ifndef MSA_HEADS
#define MSA_HEADS 16   // TP4 per-rank q heads
#endif
#ifndef MSA_BQ
#define MSA_BQ 8
#endif
constexpr int HEADS = MSA_HEADS; // q heads per rank (TP4:16)
constexpr int KVH = 1;          // kv heads per rank (kv_head replicated across TP)
constexpr int G = HEADS / KVH;  // per-rank GQA group (TP4:16)
constexpr int D = 128;          // head_dim (qk == v)
constexpr int BQ = MSA_BQ;       // query positions packed per q-block (TP4:8)
constexpr int M = BQ * G;       // 128 = MMA-M (paper 4.2 query concat, per-rank)
static_assert(M == 128, "M128 kernel requires BQ*G == 128");
static_assert(G * KVH == HEADS, "G derivation");
constexpr int BLOCK_K = 128;    // indexer topk block granularity (tokens)
constexpr int B_I = 64;         // KV subtile per pipeline buffer (BLOCK_K/2)
constexpr int NUM_THREADS = 128 * 3;  // WG0+WG1 consumers, WG2 producer
constexpr int CONSUMER_REGS = 216;    // donor-verified setmaxnreg split
constexpr int PRODUCER_REGS = 72;     // 216*256 + 72*128 = 64512 <= 64K
constexpr float MAX_INIT_VAL = -1e30f;  // -inf substitute (donor MAX_INIT_VAL)
constexpr uint32_t NB_Q_READY = 1;  // named barrier: Q fp8 smem ready (256)
constexpr uint32_t NB_STORE = 2;    // named barrier: O smem staged (256)
#if MSA_Q_TMA
constexpr uint32_t Q_TMA_BYTES = M * D * sizeof(bf16);  // 32KB, 2 box loads
#endif

// ---------------------------------------------------------------------------
// [ANCHOR-A] GMMA atoms.  Newer CUTLASS (sglang/flashinfer-era, donor-proven
// spelling) = GMMA::MMA_*; older = cute::SM90_*.  -DMSA_GMMA_OLDNAMES flips.
// ---------------------------------------------------------------------------
#ifndef MSA_GMMA_OLDNAMES
using AtomQK = GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>;
using AtomPV = GMMA::MMA_64x128x32_F32E4M3E4M3_RS_TN<>;
#else
using AtomQK = SM90_64x64x32_F32E4M3E4M3_SS_TN<>;
using AtomPV = SM90_64x128x32_F32E4M3E4M3_RS_TN<>;
#endif
// QK: fp8 SS, both K-major, k=32 (2x throughput vs bf16 k=16). One WG owns a
// 64-row half of M, so a single-atom tiling suffices for both GEMMs.
using TiledMMA_QK = decltype(make_tiled_mma(AtomQK{}, Layout<Shape<_1, _1, _1>>{}));
// v2: PV now fp8 RS TN, k=32 (2x the bf16 k=16 throughput). fp8 GMMA is
// TN-only, so V must be PHYSICALLY transposed in smem ([token,dim] ->
// Vt[dim,token]) — done by the producer with the FlashMLA/FA3-verified
// LDSM_T -> byte_perm -> STSM_N 64x64 tile transpose (SmemTransposeFp8_64x64
// below, ported from m64/A1). A = P fp8 registers (permute_Cregs_fp8 + fp8
// acc->Aregs reinterpret). The B_I=64,D=128 V subtile is M-independent, so the
// transpose geometry is byte-identical to m64; only the consumer runs twice
// (once per 64-row WG half) instead of once.
using TiledMMA_PV = decltype(make_tiled_mma(AtomPV{}, Layout<Shape<_1, _1, _1>>{}));

// ---------------------------------------------------------------------------
// smem layouts (all GMMA-canonical swizzle atoms; D=128 divides SW128 exactly)
// ---------------------------------------------------------------------------
// Q: fp8, K(=dim)-major, [M=128, D=128]; per-WG 64-row halves are contiguous
// because tile_to_shape stacks the 8-row atoms along M first.
using SmemLayoutQFull = decltype(coalesce(
    tile_to_shape(GMMA::Layout_K_SW128_Atom<fp8>{}, Shape<Int<M>, Int<D>>{}, Step<_1, _2>{}),
    Shape<_1, _1>{}));
using SmemLayoutQHalf = decltype(coalesce(
    tile_to_shape(GMMA::Layout_K_SW128_Atom<fp8>{}, Shape<Int<64>, Int<D>>{}, Step<_1, _2>{}),
    Shape<_1, _1>{}));
// K: fp8, K-major, [B_I=64, D=128] (B operand of QK TN — dim-contiguous, the
// exact rev8/block_sparse_mqa_fp8 fp8 GMMA layout).
using SmemLayoutK = SmemLayoutQHalf;
// ---------------------------------------------------------------------------
// v2: fp8 V smem transpose (FlashMLA PR#54 by @endurehero / FA3
// SmemTranspose64x64 — ported verbatim from m64/A1 dense_fp8_transpose_v.h).
// 64x64 fp8 tiles: LDSM_T -> __byte_perm -> STSM_N. The struct also DEFINES the
// canonical src/dst smem layouts (SW64 atoms). B_I=64,D=128 is identical to
// m64, so this transposer is byte-for-byte the same as A1's.
// ---------------------------------------------------------------------------
template <int kBlockN, int kHeadDim>
struct SmemTransposeFp8_64x64 {
  static_assert((kBlockN % 64 == 0) && (kHeadDim % 64 == 0));
  using Element = fp8;
  using TransposeShapeAtomV = Shape<_64, _64>;
  using SmemLayoutAtomV =
      decltype(tile_to_shape(GMMA::Layout_K_SW64_Atom<Element>{}, TransposeShapeAtomV{}));
  using SmemLayoutV =
      decltype(tile_to_shape(SmemLayoutAtomV{}, Shape<Int<kBlockN>, Int<kHeadDim>>{}));
  // src view factored for LDSM
  using SmemLayoutDivideV = decltype(tiled_divide(SmemLayoutV{}, TransposeShapeAtomV{}));
  using SmemShapeLDSM = Shape<Shape<_8, _8>, Shape<_16, _4>>;
  using FactoringShapeV = decltype(make_shape(
      SmemShapeLDSM{}, shape<1>(SmemLayoutDivideV{}), shape<2>(SmemLayoutDivideV{})));
  using SmemLayoutTransposeV =
      decltype(composition(SmemLayoutDivideV{}, make_layout(FactoringShapeV{})));
  // dst (memory-transposed) + view factored for STSM
  using SmemLayoutVt =
      decltype(tile_to_shape(SmemLayoutAtomV{}, Shape<Int<kHeadDim>, Int<kBlockN>>{}));
  using SmemLayoutVtTrans = decltype(composition(
      SmemLayoutVt{}, make_ordered_layout(product_each(shape(SmemLayoutV{})), Step<_2, _1>{})));
  using SmemLayoutDivideVt = decltype(tiled_divide(SmemLayoutVtTrans{}, TransposeShapeAtomV{}));
  using SmemShapeSTSM = Shape<Shape<_16, _4>, Shape<_16, _4>>;
  using FactoringShapeVt = decltype(make_shape(
      SmemShapeSTSM{}, shape<1>(SmemLayoutDivideVt{}), shape<2>(SmemLayoutDivideVt{})));
  using SmemLayoutTransposeVt =
      decltype(composition(SmemLayoutDivideVt{}, make_layout(FactoringShapeVt{})));

  using ldsm_thread_shape = Shape<_4, _1, _8, _4>;
  using ldsm_value_shape = Shape<_2, _8, _2, _1>;
  using ldsm_value_stride = Stride<_2, _4, _1, _0>;
  using TiledCopyLDSM = decltype(make_tiled_copy(
      Copy_Atom<SM75_U16x8_LDSM_T, Element>{}, Layout<ldsm_thread_shape>{},
      Layout<ldsm_value_shape, ldsm_value_stride>{}));
  TiledCopyLDSM tiled_copy_ldsm;

  using stsm_thread_shape = Shape<_4, _1, _8, _4>;
  using stsm_value_shape = Shape<_4, _4, _2, _1>;
  using stsm_value_stride = Stride<_1, _8, _4, _0>;
  using TiledCopySTSM = decltype(make_tiled_copy(
      Copy_Atom<SM90_U32x4_STSM_N, Element>{}, Layout<stsm_thread_shape>{},
      Layout<stsm_value_shape, stsm_value_stride>{}));
  TiledCopySTSM tiled_copy_stsm;

  template <class SmemTensor, class SmemTensorOut>
  CUTLASS_DEVICE void transpose_pair(
      SmemTensor&& s_in0, SmemTensorOut&& s_out0, SmemTensor&& s_in1, SmemTensorOut&& s_out1) {
    auto tid = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
    auto thr_copy_ldsm = tiled_copy_ldsm.get_thread_slice(tid);
    auto thr_copy_stsm = tiled_copy_stsm.get_thread_slice(tid);
    auto tXsX0 = thr_copy_ldsm.partition_S(s_in0);
    auto tXrX0 = make_tensor<Element>(shape(tXsX0));
    auto tXsX_out0 = thr_copy_stsm.partition_D(s_out0);
    auto tXsX1 = thr_copy_ldsm.partition_S(s_in1);
    auto tXrX1 = make_tensor<Element>(shape(tXsX1));
    auto tXsX_out1 = thr_copy_stsm.partition_D(s_out1);
    auto data0 = tXrX0.data();
    auto data1 = tXrX1.data();
    cute::copy(tiled_copy_ldsm, tXsX0, tXrX0);
    cute::copy(tiled_copy_ldsm, tXsX1, tXrX1);
    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < size(tXrX0); n += 8) {
      uint32_t* d0 = reinterpret_cast<uint32_t*>(&data0[n]);
      uint32_t* d1 = reinterpret_cast<uint32_t*>(&data1[n]);
      auto upper0 = d0[0];
      auto lower0 = d0[1];
      auto upper1 = d1[0];
      auto lower1 = d1[1];
      d0[0] = __byte_perm(upper0, lower0, 0x6420);
      d0[1] = __byte_perm(upper0, lower0, 0x7531);
      d1[0] = __byte_perm(upper1, lower1, 0x6420);
      d1[1] = __byte_perm(upper1, lower1, 0x7531);
    }
    cute::copy(tiled_copy_stsm, tXrX0, tXsX_out0);
    cute::copy(tiled_copy_stsm, tXrX1, tXsX_out1);
  }
};

using TransposeV = SmemTransposeFp8_64x64<B_I, D>;
using SmemLayoutVsrc = typename TransposeV::SmemLayoutV;   // [B_I tok, D dim]
using SmemLayoutVt = typename TransposeV::SmemLayoutVt;    // [D dim, B_I tok]

struct SharedMemoryPlan {
  union {
    array_aligned<bf16, M * D, 1024> q_bf16;  // TMA landing pad (2 chunk boxes)
    array_aligned<bf16, M * D, 1024> o;       // epilogue staging [M][D] row-major
  } qo;
  array_aligned<fp8, M * D, 1024> q8;         // Q fp8 (SmemLayoutQFull)
  array_aligned<fp8, B_I * D, 1024> k[2];     // K double buffer (SmemLayoutK)
  array_aligned<fp8, B_I * D, 1024> v_src[2];  // v2: raw fp8 V gather [tok, dim]
  array_aligned<fp8, D * B_I, 1024> vt[2];     // v2: transposed Vt [dim, tok]
  int kv_pos[2][B_I];  // absolute KV position per token col; INT_MAX = invalid
                       // (folds -1-pad + pos>=seq_len; consumer adds per-row causal)
  transac_bar_t bar_q;            // TMA Q transaction barrier (init 1 + expect_tx)
  transac_bar_t bar_kv_ready[2];  // producer -> consumers (init 128)
  transac_bar_t bar_kv_free[2];   // consumers -> producer (init 256)
  // NAN-FIX A1 (2026-07-09, ported to m128): the fp8-PV V-transpose LDSM reads
  // smem written by cp.async on OTHER producer threads. cp.async.wait_group is
  // per-thread scope, so it does NOT establish that cross-thread completion —
  // the A1 racecheck proved a bf16-era sync-load path insufficient. Each
  // producer thread signals this mbarrier via cp.async.mbarrier.arrive.noinc
  // once its own V cp.async landed; the whole WG waits for all 128 before any
  // thread LDSMs the tile. init 128 = all producer threads.
  transac_bar_t bar_v_copied[2];  // producer V cp.async landed (init 128)
  // [ANCHOR-D] occupancy pad: force 1 CTA/SM (donor-equivalent) so the
  // setmaxnreg 216/72 budget (64512 regs) can never be contended by a
  // co-resident CTA. Costs nothing we'd otherwise use.
  char occupancy_pad[20 * 1024];
};
static_assert(sizeof(SharedMemoryPlan) < 224 * 1024, "smem budget");

struct M3Params {
  const bf16* __restrict__ q;            // [total_q, HEADS, D]
  // C6 vLLM port: unified KV cache [num_blocks, 2, 128, num_kv_heads, D] fp8
  // (K = [:,0], V = [:,1]). Strides passed from host (element = byte, fp8).
  const uint8_t* __restrict__ kv_cache;  // vLLM unified paged KV
  int64_t kv_s_blk, kv_s_kv, kv_s_pos, kv_s_h;  // kv_cache.stride() (page,K/V,pos,head)
  const int* __restrict__ topk_idx;      // [KVH, total_qblk, topk], -1 right-pad
  // R14 attack1 S3: real_topk / blk_batch / blk_inseq are GONE. The kernel now
  // derives them on-device from cu_seqblocks (b_i/qblk_i by binary search) and
  // topk_idx (rk by counting valid entries), so the wrapper no longer builds or
  // launches them per layer — try_forward becomes pure-launch.
  // C6 vLLM port: block_table [num_reqs, max_blocks]; slot = page*128 + pos%128.
  const int* __restrict__ block_table;   // [max_reqs, max_blocks]
  const int* __restrict__ cu_seqlens;    // [batch+1]
  const int* __restrict__ cu_seqblocks;  // [batch+1]
  const int* __restrict__ seq_lens;      // [batch]
  const int* __restrict__ prefix_lens;   // [batch]
  bf16* __restrict__ out;                // [total_q, HEADS, D]
  int undo_mode;                // v2 fp8-V-transpose output col-perm undo:
                                // 0=none, 1=donor shfl-xor4 swap, 2=reg-only
                                // bit0<->bit3 swap (MSA_FP8_UNDO env, default 0
                                // — the single 64x128 Vt tile needs no undo,
                                // same A/B verdict as m64/A1)
  int total_qblk;
  int batch;             // S3: cu_seqblocks has batch+1 entries (binsearch hi)
  int topk;
  int64_t bt_stride;     // C6 vLLM port: block_table.stride(0) (max_blocks)
  float sm_scale_log2e;  // sm_scale * log2(e), folded into the exp2 exponent
};

struct TmaParams {
  CUtensorMap desc_q;
};

// ---------------------------------------------------------------------------
// R14 attack1 S3: on-device replacement for the host-built blk_batch/blk_inseq
// /real_topk tensors. The wrapper used to precompute, per layer, which batch a
// global q-block bx belongs to (blk_batch), its in-seq block index (blk_inseq),
// and the number of valid topk entries (real_topk). All three are recoverable
// from tensors the kernel already receives:
//   b_i    = the segment of cu_seqblocks that contains bx
//            (cu_seqblocks[b_i] <= bx < cu_seqblocks[b_i+1])
//   qblk_i = bx - cu_seqblocks[b_i]
//   tk_row = cu_seqblocks[b_i] + qblk_i == bx  (so tk_row is just bx)
//   rk     = count of topk_idx[kh, bx, :] entries >= 0 (right-padded by -1)
// Binary search over cu_seqblocks (batch+1 entries) is O(log batch), run once
// per CTA. rk is counted once by thread 0 and broadcast via shared memory (the
// original real_topk was a per-CTA scalar __ldg; the row scan is 16 loads by
// one thread, cheaper than a per-layer host reduction + tensor alloc + launch).
// ---------------------------------------------------------------------------
// upper_bound - 1: largest b in [0, batch) with cu_seqblocks[b] <= bx.
__forceinline__ __device__ int msa_find_batch(
    const int* __restrict__ cu_seqblocks, int batch, int bx) {
  int lo = 0, hi = batch;  // search b_i in [0, batch)
  // invariant: cu_seqblocks[lo] <= bx, cu_seqblocks[hi] > bx (hi==batch => last)
  while (hi - lo > 1) {
    int mid = (lo + hi) >> 1;
    if (__ldg(cu_seqblocks + mid) <= bx) lo = mid; else hi = mid;
  }
  return lo;
}

// count valid (>= 0) entries in topk_idx[kh, tk_row, :]. Entries are right-padded
// with -1 by contract, so this equals the old real_topk[kh*total_qblk+tk_row].
__forceinline__ __device__ int msa_count_real_topk(
    const int* __restrict__ topk_idx, int kh, int total_qblk, int tk_row,
    int topk) {
  const int* row = topk_idx + ((int64_t)kh * total_qblk + tk_row) * topk;
  int rk = 0;
  CUTE_UNROLL
  for (int i = 0; i < topk; ++i) rk += (__ldg(row + i) >= 0);
  return rk;
}

// ---------------------------------------------------------------------------
// device helpers (donor: sparse_mla_q8kv8_prefill_sm90/helpers.h)
// ---------------------------------------------------------------------------
__forceinline__ __device__ void
cp_async_16B(void* dst, const void* src, bool pred, int64_t cache_policy) {
  uint32_t dst_addr = cute::cast_smem_ptr_to_uint(dst);
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2, %3;\n" ::"r"(dst_addr),
      "l"(src), "r"(pred ? 16 : 0), "l"(cache_policy));
}

__forceinline__ __device__ int64_t createpolicy_evict_last() {
  int64_t res;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0; \n\t" : "=l"(res) :);
  return res;
}

// wgmma A/C fragment row map (PTX wgmma-64n16 layout): local_row_idx in {0,1}
__forceinline__ __device__ int get_AorC_row_idx(int local_row_idx, int idx_in_warpgroup) {
  return (idx_in_warpgroup / 32) * 16 + local_row_idx * 8 + (idx_in_warpgroup % 32 / 4);
}

#if MSA_Q_TMA
// [ANCHOR-B] raw-PTX TMA tiled 3D load (version-proof vs SM90_TMA_LOAD_3D
// signature churn across CUTLASS releases). Operand form copied from
// cute/arch/copy_sm90_tma.hpp.
__forceinline__ __device__ void tma_load_3d(
    const CUtensorMap* desc, transac_bar_t& bar, void* smem_dst, int32_t c0, int32_t c1, int32_t c2) {
  uint64_t desc_addr = reinterpret_cast<uint64_t>(desc);
  uint32_t smem_ptr = cute::cast_smem_ptr_to_uint(smem_dst);
  uint32_t mbar_ptr = cute::cast_smem_ptr_to_uint(reinterpret_cast<void*>(&bar));
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4, %5}], [%2];"
      :
      : "r"(smem_ptr), "l"(desc_addr), "r"(mbar_ptr), "r"(c0), "r"(c1), "r"(c2)
      : "memory");
}
#endif

// donor helpers.h gemm_ss / gemm_rs (verbatim modulo namespace)
template <typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
__forceinline__ __device__ void gemm_ss(
    bool clear_accum, TiledMma tiled_mma, Tensor0 const& sA, Tensor1 const& sB, Tensor2& rC,
    int idx_in_warpgroup) {
  auto thr_mma = tiled_mma.get_slice(idx_in_warpgroup);
  Tensor sA_frag = thr_mma.partition_fragment_A(sA);
  Tensor sB_frag = thr_mma.partition_fragment_B(sB);
  static_assert(size<2>(sA_frag) == size<2>(sB_frag));
  warpgroup_fence_operand(rC);
  warpgroup_arrive();
  tiled_mma.accumulate_ = clear_accum ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < size<2>(sA_frag); ++k) {
    cute::gemm(tiled_mma, sA_frag(_, _, k), sB_frag(_, _, k), rC);
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
  }
  warpgroup_fence_operand(rC);
}

template <typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
__forceinline__ __device__ void gemm_rs(
    bool clear_accum, TiledMma tiled_mma, Tensor0 rA_frag, Tensor1 const& sB, Tensor2& rC,
    int idx_in_warpgroup) {
  auto thr_mma = tiled_mma.get_slice(idx_in_warpgroup);
  Tensor sB_frag = thr_mma.partition_fragment_B(sB);
  static_assert(size<2>(rA_frag) == size<2>(sB_frag));
  warpgroup_fence_operand(const_cast<Tensor0&>(rA_frag));
  warpgroup_fence_operand(rC);
  warpgroup_arrive();
  tiled_mma.accumulate_ = clear_accum ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < size<2>(rA_frag); ++k) {
    cute::gemm(tiled_mma, rA_frag(_, _, k), sB_frag(_, _, k), rC);
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
  }
  warpgroup_fence_operand(rC);
  warpgroup_fence_operand(const_cast<Tensor0&>(rA_frag));
}

// ---------------------------------------------------------------------------
// [ANCHOR-C] FA3 hopper utils, bf16(2-byte) branch only:
// SM90 C-fragment ((2,2,N/8),MMA_M,MMA_N) -> RS A-fragment ((2,2,2),MMA_M,K/16)
// — for 16-bit types the QK accumulator thread-ownership IS the PV A-operand
// ownership (no register permutation; fp8 would additionally need
// permute_Cregs_fp8, which is exactly why v1 keeps PV bf16).
// ---------------------------------------------------------------------------
template <typename Layout0>
__forceinline__ __device__ auto convert_layout_acc_Aregs_16b(Layout0 acc_layout) {
  static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
  static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
  static_assert(decltype(rank(acc_layout))::value == 3);
  auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});  // ((2, N/16))
  return make_layout(
      make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)),
      get<1>(acc_layout),
      coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
}

// v2: fp8(1-byte) branch of FA3 convert_layout_acc_Aregs (donor
// dense_fp8_utils.h verbatim, ported from m64/A1): ((2,2,N/8),M,N) ->
// ((4,2,2),M,(N/32,N)). Combines modes <0,0>/<0,1> into one — requires the
// permute_Cregs_fp8 register swap below to be a legal fp8 RS A-operand.
template <typename Layout0>
__forceinline__ __device__ auto convert_layout_acc_Aregs_fp8(Layout0 acc_layout) {
  static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
  static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
  static_assert(decltype(rank(acc_layout))::value == 3);
  static_assert(decltype(stride<0, 0>(acc_layout))::value == 1);
  static_assert(decltype(stride<0, 1>(acc_layout))::value == 2);
  auto l = logical_divide(get<0, 2>(acc_layout), Tile<Layout<Shape<_2, _2>>>{});
  return make_layout(
      make_layout(Layout<_4>{}, get<0, 0, 0>(l), get<0, 0, 1>(l)),
      get<1>(acc_layout),
      coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
}

// v2: donor permute_Cregs_fp8 (verbatim, ported from m64/A1): pairwise 64-bit
// register swaps that turn the QK f32 C-fragment ownership into the fp8 RS
// A-operand ownership.
template <typename Fragment>
__forceinline__ __device__ void permute_Cregs_fp8(Fragment& frag) {
  static_assert(decltype(size<0, 0>(frag))::value == 2);
  static_assert(decltype(size<0, 1>(frag))::value == 2);
  static_assert(decltype(size<0, 2>(frag))::value % 2 == 0);
  static_assert(decltype(stride<0, 0>(frag))::value == 1);
  static_assert(sizeof(typename Fragment::value_type) == 4);
  Tensor frag_64b = group_modes<1, 3>(recast<uint2>(frag));
  CUTLASS_PRAGMA_UNROLL
  for (int mi = 0; mi < size<1>(frag_64b); ++mi) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0, 2>(frag_64b) / 2; ++i) {
      uint2& x = frag_64b(make_coord(_0{}, _1{}, 2 * i), mi);
      uint2& y = frag_64b(make_coord(_0{}, _0{}, 2 * i + 1), mi);
      const uint2 tmp = x;
      x = y;
      y = tmp;
    }
  }
}

template <typename Engine, typename Layout, typename EngineOut>
__forceinline__ __device__ void
convert_type_out(Tensor<Engine, Layout> const& tensor, Tensor<EngineOut, Layout>& out) {
  using From_type = typename Engine::value_type;
  using To_type = typename EngineOut::value_type;
  static constexpr int FragmentSize =
      std::max(sizeof(From_type) / sizeof(To_type), sizeof(To_type) / sizeof(From_type));
  static_assert(CUTE_STATIC_V(size(tensor)) % FragmentSize == 0);
  Tensor frag = recast<cutlass::Array<From_type, FragmentSize> const>(tensor);
  Tensor out_frg = recast<cutlass::Array<To_type, FragmentSize>>(out);
  static_assert(size(frag) == size(out_frg));
  cutlass::NumericArrayConverter<To_type, From_type, FragmentSize> convert_op;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(frag); ++i) out_frg[i] = convert_op(frag[i]);
}

// ---------------------------------------------------------------------------
// kernel
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(NUM_THREADS, 1) msa_cute_prefill_kernel(
    const __grid_constant__ M3Params params, const __grid_constant__ TmaParams tma) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  const int bx = blockIdx.x;   // global q-block
  const int kh = blockIdx.y;   // kv head (per-rank: KVH==1 so always 0)
  const int wg = threadIdx.x / 128;
  const int lane = threadIdx.x % 128;

  extern __shared__ char wksp_raw[];
  // manual 1KB alignment: SW128 GMMA smem descriptors need 1024B-aligned bases
  SharedMemoryPlan& plan = *reinterpret_cast<SharedMemoryPlan*>(
      (reinterpret_cast<uintptr_t>(wksp_raw) + 1023) & ~static_cast<uintptr_t>(1023));

  // S3: b_i/qblk_i from cu_seqblocks binary search (was blk_batch/blk_inseq).
  const int b_i = msa_find_batch(params.cu_seqblocks, params.batch, bx);
  const int qblk_i = bx - __ldg(params.cu_seqblocks + b_i);
  const int q_start = __ldg(params.cu_seqlens + b_i);
  const int q_len = __ldg(params.cu_seqlens + b_i + 1) - q_start;
  // tk_row = cu_seqblocks[b_i] + qblk_i == bx by construction (S3).
  const int tk_row = bx;
  const int seq_len = __ldg(params.seq_lens + b_i);
  const int prefix_len = __ldg(params.prefix_lens + b_i);
  // C6 vLLM port: sid/slot_ids removed — bt_base derived from b_i in producer.
  const int q0 = qblk_i * BQ;
  // rev8 real_topk pad-skip: topk_idx is right-padded by contract; entries
  // [0, rk) are valid, the kv_pos sentinel + mask keep it safe regardless.
  // S3: count valid topk entries on-device (was real_topk[kh*total_qblk+row]).
  const int rk = msa_count_real_topk(params.topk_idx, kh, params.total_qblk,
                                     tk_row, params.topk);

  if (threadIdx.x == 0) {
#if MSA_Q_TMA
    prefetch_tma_descriptor(reinterpret_cast<TmaDescriptor const*>(&tma.desc_q));
#endif
    plan.bar_q.init(1);
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
      plan.bar_kv_ready[h].init(128);  // all producer threads arrive
      plan.bar_kv_free[h].init(256);   // both consumer WGs arrive
      plan.bar_v_copied[h].init(128);  // all producer V cp.async arrive
    }
    fence_barrier_init();
  }
  __syncthreads();

#if MSA_Q_TMA
  // ---- Q TMA: 2 box loads of [d:64, h:16, q:8] bf16 (32KB total). OOB rows
  // (q >= total_q) are zero-filled by TMA; intra-batch tail rows read the
  // next sequence's Q — both are discarded by the guarded epilogue store.
  if (threadIdx.x == 0) {
    plan.bar_q.arrive_and_expect_tx(Q_TMA_BYTES);
    CUTE_UNROLL
    for (int c = 0; c < 2; ++c) {
      tma_load_3d(&tma.desc_q, plan.bar_q, plan.qo.q_bf16.data() + c * (BQ * G * 64),
                  c * 64, kh * G, q_start + q0);
    }
  }
#endif

  if (wg < 2) {
    // ======================================================================
    // CONSUMER WG0 / WG1 — M rows [wg*64, wg*64+64)
    // ======================================================================
    cutlass::arch::warpgroup_reg_alloc<CONSUMER_REGS>();
    const int tid256 = threadIdx.x;  // 0..255 across the two consumer WGs

    // ---- Q -> fp8 smem (cooperative, 256 threads, 16-elem/16B units) ----
    {
      Tensor sQ8 = make_tensor(make_smem_ptr(plan.q8.data()), SmemLayoutQFull{});
#if MSA_Q_TMA
      plan.bar_q.wait(0);
#endif
      CUTE_UNROLL
      for (int t = 0; t < (M * D / 16) / 256; ++t) {  // 4 units/thread
        const int u = tid256 + t * 256;
        const int r = u >> 3;          // M row = qo*G + h
        const int d0 = (u & 7) * 16;   // 16-elem-aligned dim offset
        alignas(16) fp8 q16[16];
#if MSA_Q_TMA
        // TMA chunk layout: chunk c = d0/64, then [qo][h][d%64]
        const bf16* src = plan.qo.q_bf16.data() + (d0 / 64) * (BQ * G * 64) +
                          (r / G) * (G * 64) + (r % G) * 64 + (d0 % 64);
#else
        // [ANCHOR-B] fallback: direct global load, row-clamped (rev8 style)
        int qq = q0 + r / G;
        qq = qq < q_len - 1 ? qq : q_len - 1;
        qq = qq > 0 ? qq : 0;
        const bf16* src =
            params.q + ((int64_t)(q_start + qq) * HEADS + kh * G + (r % G)) * D + d0;
#endif
        CUTE_UNROLL
        for (int e = 0; e < 16; ++e) q16[e] = fp8(float(src[e]));
        *reinterpret_cast<uint4*>(&sQ8(r, d0)) = *reinterpret_cast<const uint4*>(q16);
      }
      fence_view_async_shared();  // generic-proxy stores -> wgmma async proxy
      NamedBarrier::arrive_and_wait(256, NB_Q_READY);
    }

    Tensor sQh = make_tensor(make_smem_ptr(plan.q8.data() + wg * 64 * D), SmemLayoutQHalf{});
    Tensor rP = partition_fragment_C(TiledMMA_QK{}, Shape<Int<64>, Int<B_I>>{});   // 32 f32
    Tensor rO = partition_fragment_C(TiledMMA_PV{}, Shape<Int<64>, Int<D>>{});     // 64 f32
    using RP8Layout = decltype(convert_layout_acc_Aregs_fp8(rP.layout()));
    Tensor rP8 = make_tensor<fp8>(RP8Layout{});  // single fp8 staging is enough:
                                                 // PV(h) drains before next convert
    cute::fill(rO, 0.0f);
    float rM[2] = {MAX_INIT_VAL, MAX_INIT_VAL};  // scaled(log2) domain, donor style
    float rL[2] = {0.0f, 0.0f};
    const float scale = params.sm_scale_log2e;
    // per-thread absolute query positions of its two C-fragment rows
    int q_abs[2];
    CUTE_UNROLL
    for (int row = 0; row < 2; ++row) {
      const int r = wg * 64 + get_AorC_row_idx(row, lane);
      q_abs[row] = prefix_len + q0 + r / G;  // tail rows overshoot — discarded
    }

    int phase = 0;
    CUTE_NO_UNROLL
    for (int p = 0; p < rk; ++p) {
      CUTE_UNROLL
      for (int half = 0; half < 2; ++half) {
        plan.bar_kv_ready[half].wait(phase);

        // ---- QK^T: fp8 SS wgmma, both operands K-major ----
        Tensor sK = make_tensor(make_smem_ptr(plan.k[half].data()), SmemLayoutK{});
        gemm_ss(/*clear=*/true, TiledMMA_QK{}, sQh, sK, rP, lane);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(rP);

        // ---- mask + online softmax (exp2 domain; donor register layout) ----
        const int* kvpos = plan.kv_pos[half];
        CUTE_UNROLL
        for (int row = 0; row < 2; ++row) {
          float cur_max = -INFINITY;
          CUTE_UNROLL
          for (int i = row * 2; i < size(rP); i += 4) {
            const int col = 8 * (i / 4) + (lane % 4) * 2;
            if (kvpos[col] > q_abs[row]) rP(i) = -INFINITY;      // causal | pad | >seq
            if (kvpos[col + 1] > q_abs[row]) rP(i + 1) = -INFINITY;
            cur_max = fmaxf(cur_max, fmaxf(rP(i), rP(i + 1)));
          }
          cur_max = fmaxf(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
          cur_max = fmaxf(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));
          cur_max *= scale;
          const float new_max = fmaxf(rM[row], cur_max);
          const float alpha = exp2f(rM[row] - new_max);
          CUTE_UNROLL
          for (int i = row * 2; i < size(rO); i += 4) {
            rO(i) *= alpha;
            rO(i + 1) *= alpha;
          }
          float cur_sum = 0.0f;
          CUTE_UNROLL
          for (int i = row * 2; i < size(rP); i += 4) {
            const float p0 = exp2f(rP(i) * scale - new_max);
            const float p1 = exp2f(rP(i + 1) * scale - new_max);
            rP(i) = p0;
            rP(i + 1) = p1;
            cur_sum += p0 + p1;
          }
          rL[row] = rL[row] * alpha + cur_sum;
          rM[row] = new_max;
        }

        // ---- P f32 -> fp8 RS A-regs, PV fp8 wgmma on transposed Vt ----
        permute_Cregs_fp8(rP);
        Tensor rP_A = make_tensor(rP.data(), convert_layout_acc_Aregs_fp8(rP.layout()));
        convert_type_out(rP_A, rP8);
        Tensor sVt = make_tensor(make_smem_ptr(plan.vt[half].data()), SmemLayoutVt{});
        gemm_rs(/*clear=*/false, TiledMMA_PV{}, rP8, sVt, rO, lane);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(rO);
        plan.bar_kv_free[half].arrive();  // producer may refill this buffer
      }
      phase ^= 1;
    }

    // v2: undo the fp8-V-transpose output column permutation before the
    // epilogue. Runtime-selectable so ONE build A/Bs all candidates
    // (MSA_FP8_UNDO): 0=none, 1=donor cross-thread swap, 2=register-only col
    // bit0<->bit3 swap. Row-wise ops (alpha rescale, 1/L) commute with any
    // column permutation, so a single undo here is exact. Ported from m64/A1;
    // the C-fragment ownership is per-64-row-WG identical, so the undo math is
    // unchanged (get_AorC_row_idx uses lane only, no wg offset in the perm).
    if (params.undo_mode == 1) {
      const int t_bit = (threadIdx.x >> 2) & 1;
      CUTE_UNROLL
      for (int g = 0; g < size(rO) / 4; ++g) {
        const float a = rO(4 * g + 0), b = rO(4 * g + 1);
        const float c = rO(4 * g + 2), d = rO(4 * g + 3);
        const float send0 = t_bit ? a : c;
        const float send1 = t_bit ? b : d;
        const float recv0 = __shfl_xor_sync(0xffffffff, send0, 4);
        const float recv1 = __shfl_xor_sync(0xffffffff, send1, 4);
        if (t_bit == 0) {
          rO(4 * g + 2) = recv0;
          rO(4 * g + 3) = recv1;
        } else {
          rO(4 * g + 0) = recv0;
          rO(4 * g + 1) = recv1;
        }
      }
    } else if (params.undo_mode == 2) {
      CUTE_UNROLL
      for (int j = 0; j < size(rO) / 8; ++j) {
        CUTE_UNROLL
        for (int v1 = 0; v1 < 2; ++v1) {
          const int ia = 8 * j + 2 * v1 + 1;
          const int ib = 8 * j + 4 + 2 * v1;
          const float tmp = rO(ia);
          rO(ia) = rO(ib);
          rO(ib) = tmp;
        }
      }
    }

    // ---- epilogue: 1/L normalize -> smem stage -> guarded 16B global store
    rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 1);
    rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 2);
    rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 1);
    rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 2);
    const float inv_l[2] = {rL[0] > 0.0f ? 1.0f / rL[0] : 0.0f,
                            rL[1] > 0.0f ? 1.0f / rL[1] : 0.0f};
    bf16* sO = plan.qo.o.data();  // union with q_bf16 (Q consumed in prologue)
    CUTE_UNROLL
    for (int i = 0; i < size(rO); ++i) {
      const int n = 8 * (i / 4) + (lane % 4) * 2 + (i % 2);
      const int row1 = (i % 4) >= 2;
      const int r = wg * 64 + get_AorC_row_idx(row1, lane);
      sO[r * D + n] = bf16(rO(i) * inv_l[row1]);
    }
    NamedBarrier::arrive_and_wait(256, NB_STORE);
    CUTE_UNROLL
    for (int t = 0; t < (M * D / 8) / 256; ++t) {  // 8 x 16B units/thread
      const int u = tid256 + t * 256;
      const int r = u / (D / 8);
      const int cu = u % (D / 8);
      const int qo = r / G;
      if (q0 + qo < q_len) {  // M-pack row unmap + tail guard (rev8-identical)
        const int64_t dst =
            ((int64_t)(q_start + q0 + qo) * HEADS + kh * G + (r % G)) * D + cu * 8;
        *reinterpret_cast<uint4*>(params.out + dst) =
            *reinterpret_cast<const uint4*>(sO + r * D + cu * 8);
      }
    }

  } else {
    // ======================================================================
    // PRODUCER WG2 — paged topk gather into double-buffered K/V smem
    // ======================================================================
    cutlass::arch::warpgroup_reg_dealloc<PRODUCER_REGS>();
    const int ig = lane % 8;   // 8 threads x 16B cover one 128B token row
    const int grp = lane / 8;  // 16 token rows per pass, 4 passes
    const int* tk_ptr = params.topk_idx + ((int64_t)kh * params.total_qblk + tk_row) * params.topk;
    // C6 vLLM port: block_table row for this request (b_i = batch index);
    // replaces r2t_base = sid * max_kv_len.
    const int64_t bt_base = (int64_t)b_i * params.bt_stride;
    const int64_t cpol = createpolicy_evict_last();
    // fresh-mbarrier trick (pipelined_v018 / donor): waiting parity 1 on a
    // fresh barrier completes immediately -> no special-casing iteration 0.
    int prod_phase = 1;
    int v_phase_h[2] = {0, 0};  // per-half parity for bar_v_copied wait
    TransposeV transpose_v;  // v2: fp8 V 64x64 tile transposer (LDSM_T/STSM_N)

    CUTE_NO_UNROLL
    for (int p = 0; p < rk; ++p) {
      const int tkid = __ldg(tk_ptr + p);
      // HANG-FIX (2026-07-09, midneg_oob repro; ported from m64/A1): the live
      // indexer can emit a topk row where a mid -1 (pad) is IMMEDIATELY followed
      // by an out-of-range block id (tkid >= n_blocks). Each alone passes, but
      // the COMBINATION deadlocked the producer/consumer warp-spec handshake
      // because an oob block id was NOT clamped (only tkid<0 was). Normalize
      // BOTH pad and oob to one "empty" path so every invalid entry is
      // byte-identical to a plain -1 pad (which passes). Required here because
      // the fp8-PV transpose adds an LDSM/mbarrier hop that any pipeline wedge
      // now also stalls; the m128 adversarial harness covers adv_midneg_oob.
      const int n_blocks = (seq_len + BLOCK_K - 1) / BLOCK_K;  // topk-block count
      const bool bad_tk = (tkid < 0) || (tkid >= n_blocks);    // pad OR oob
      const int blk0 = bad_tk ? 0 : tkid * BLOCK_K;  // both collapse to block 0
      CUTE_UNROLL
      for (int half = 0; half < 2; ++half) {
        plan.bar_kv_free[half].wait(prod_phase);
        Tensor sK = make_tensor(make_smem_ptr(plan.k[half].data()), SmemLayoutK{});
        Tensor sVs = make_tensor(make_smem_ptr(plan.v_src[half].data()), SmemLayoutVsrc{});
        CUTE_UNROLL
        for (int lr = 0; lr < B_I / 16; ++lr) {
          const int j = lr * 16 + grp;  // token row in this 64-token subtile
          const int pos = blk0 + half * B_I + j;
          // bad_tk (pad|oob) is ALWAYS invalid — identical to the -1-pad path
          const bool valid = (!bad_tk) && (pos < seq_len);
          const int posc = pos < seq_len ? pos : seq_len - 1;  // clamped lookup
          // C6 vLLM port: unified paged KV. page = block_table[pos/128],
          // intra = pos%128; K = [:,0], V = [:,1] slices via kv_s_kv stride.
          const int page = __ldg(params.block_table + bt_base + (posc >> 7));
          const int intra = posc & 127;
          const int64_t kv_off = (int64_t)page * params.kv_s_blk
                               + (int64_t)intra * params.kv_s_pos
                               + (int64_t)kh * params.kv_s_h;
          if (ig == 0) plan.kv_pos[half][j] = valid ? pos : INT_MAX;
          // K AND V: raw fp8 16B cp.async (v2 drops the per-element fp8->bf16
          // V convert entirely — the producer is now pure copy + transpose)
          cp_async_16B(&sK(j, ig * 16),
                       params.kv_cache + kv_off + 0 * params.kv_s_kv + ig * 16,
                       true, cpol);
          // NAN-FIX A1: V stays on cp.async (async overlap kept). The
          // cross-thread completion is established below via
          // cp.async.mbarrier.arrive -> bar_v_copied wait, NOT wait_group
          // (per-thread scope) which the A1 racecheck proved insufficient.
          cp_async_16B(&sVs(j, ig * 16),
                       params.kv_cache + kv_off + 1 * params.kv_s_kv + ig * 16,
                       true, cpol);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        // Each thread signals bar_v_copied once ALL its prior cp.async (K+V of
        // this half) have completed. noinc = arrive without extra count; the
        // barrier flips when all 128 producer threads' copies have landed.
        {
          uint32_t bar_addr = cute::cast_smem_ptr_to_uint(&plan.bar_v_copied[half]);
          asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar_addr));
        }
        // wait_group still needed so THIS thread's own kv_pos (generic st) and
        // its own V bytes are visible to it; mbarrier covers cross-thread V.
        asm volatile("cp.async.wait_group 0;\n" ::);
        fence_view_async_shared();  // cp.async/kv_pos -> generic proxy (LDSM reads)
        // whole producer WG's V cp.async must land before ANY thread LDSMs the
        // tile: mbarrier (cp.async completion) is the cross-thread mechanism.
        plan.bar_v_copied[half].wait(v_phase_h[half]);
        v_phase_h[half] ^= 1;
        // NB: hardware barrier id 11. The two consumer-WG CUTLASS NamedBarriers
        // (NB_Q_READY, NB_STORE) auto-allocate to hardware ids 9 and 10 in the
        // 3-WG (384-thread) build; the m64 kernel's `bar.sync 9` collided with
        // the 256-thread NB here (SASS: BAR.SYNC 0x9,0x100 vs 0x9,0x80 ->
        // synccheck "divergent threads"). Use an id above both. This is a
        // producer-WG-only barrier (128 threads); the consumers never touch 11.
        asm volatile("bar.sync 11, 128;\n" ::: "memory");
        {  // V[tok,dim] -> Vt[dim,tok]: two 64x64 fp8 tiles, one pair call
          Tensor sV_src = as_position_independent_swizzle_tensor(make_tensor(
              make_smem_ptr(plan.v_src[half].data()),
              typename TransposeV::SmemLayoutTransposeV{}));
          Tensor sVt_dst = as_position_independent_swizzle_tensor(make_tensor(
              make_smem_ptr(plan.vt[half].data()),
              typename TransposeV::SmemLayoutTransposeVt{}));
          transpose_v.transpose_pair(
              flatten(sV_src(_, 0, 0)), flatten(sVt_dst(_, 0, 0)),
              flatten(sV_src(_, 0, 1)), flatten(sVt_dst(_, 0, 1)));
        }
        fence_view_async_shared();  // STSM stores -> async proxy (GMMA reads)
        plan.bar_kv_ready[half].arrive();
      }
      prod_phase ^= 1;
    }
  }
#else
  if (cute::thread0()) {
    CUTE_INVALID_CONTROL_PATH("msa_cute_prefill_kernel supports sm90a only");
  }
#endif
}

}  // namespace msa

// ---------------------------------------------------------------------------
// host launcher + torch binding
// ---------------------------------------------------------------------------
torch::Tensor msa_cute_prefill_forward(
    torch::Tensor q, torch::Tensor kv_cache,             // C6 vLLM: unified KV
    torch::Tensor topk_idx, torch::Tensor block_table,   // C6 vLLM: block_table
    torch::Tensor cu_seqlens, torch::Tensor cu_seqblocks,
    torch::Tensor seq_lens, torch::Tensor prefix_lens,
    double sm_scale) {
  // R14 attack1 S3: real_topk/blk_batch/blk_inseq dropped from the signature —
  // the kernel derives them on-device (binary search over cu_seqblocks + topk
  // row scan). The wrapper is now pure-launch (no per-layer host tensor build).
  // C6 vLLM port: k_cache/v_cache/req_to_token/slot_ids replaced by unified
  // kv_cache [num_blocks,2,128,num_kv_heads,D] + block_table; slot derived
  // on-device (page*128 + pos%128). slot_ids gone (b_i indexes block_table).
  using namespace msa;
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.scalar_type() == at::kBFloat16);
  TORCH_CHECK(q.dim() == 3 && q.size(1) == HEADS && q.size(2) == D,
              "m128 kernel built for per-rank heads=", HEADS,
              " dim=128; got q heads=", q.size(1),
              " (wrong TP variant — wrapper must dispatch by G)");
  TORCH_CHECK(kv_cache.scalar_type() == at::kFloat8_e4m3fn,
              "m128 requires fp8_e4m3 KV cache");
  // vLLM KV: [num_blocks, 2, 128, num_kv_heads, D]. K=[:,0] V=[:,1].
  TORCH_CHECK(kv_cache.dim() == 5 && kv_cache.size(1) == 2 &&
                  kv_cache.size(2) == 128 && kv_cache.size(3) == KVH &&
                  kv_cache.size(4) == D,
              "vLLM unified KV must be [nblk,2,128,KVH,D]");
  TORCH_CHECK(topk_idx.scalar_type() == at::kInt && topk_idx.is_contiguous());
  TORCH_CHECK(topk_idx.size(0) == KVH);
  for (auto const& t : {block_table, cu_seqlens,
                        cu_seqblocks, seq_lens, prefix_lens}) {
    TORCH_CHECK(t.scalar_type() == at::kInt && t.is_contiguous());
  }
  const int total_q = q.size(0);
  // S3: total_qblk is now topk_idx.size(1) (== cu_seqblocks[-1] by contract),
  // since blk_batch (its former source) no longer exists.
  const int total_qblk = topk_idx.size(1);
  const int batch = cu_seqblocks.size(0) - 1;
  TORCH_CHECK(cu_seqlens.size(0) == batch + 1, "cu_seqlens/cu_seqblocks batch mismatch");

  const at::cuda::CUDAGuard guard(q.device());
  auto out = torch::empty_like(q);

  M3Params p;
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  // C6 vLLM port: unified KV cache + strides (element/byte units, fp8).
  p.kv_cache = reinterpret_cast<const uint8_t*>(kv_cache.data_ptr());
  p.kv_s_blk = kv_cache.stride(0);
  p.kv_s_kv = kv_cache.stride(1);
  p.kv_s_pos = kv_cache.stride(2);
  p.kv_s_h = kv_cache.stride(3);
  p.topk_idx = topk_idx.data_ptr<int>();
  p.block_table = block_table.data_ptr<int>();
  p.bt_stride = block_table.stride(0);
  p.cu_seqlens = cu_seqlens.data_ptr<int>();
  p.cu_seqblocks = cu_seqblocks.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.prefix_lens = prefix_lens.data_ptr<int>();
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.total_qblk = total_qblk;
  p.batch = batch;
  p.topk = topk_idx.size(2);
  p.sm_scale_log2e = static_cast<float>(sm_scale * 1.4426950408889634);
  static const int undo_mode = [] {
    const char* e = std::getenv("MSA_FP8_UNDO");
    return e ? std::atoi(e) : 0;  // default 0 = no undo (m64/A1 A/B: UNDO=0
                                  // cos PASS; donor(1)/reg(2) FAIL — the single
                                  // 64x128 Vt tile needs no output col perm)
  }();
  p.undo_mode = undo_mode;

  TmaParams tma{};
#if MSA_Q_TMA
  {
    // Q [total_q, HEADS=16, 128] bf16, SWIZZLE_NONE, two 128B-inner-extent boxes
    uint64_t sizes[3] = {(uint64_t)D, (uint64_t)HEADS, (uint64_t)total_q};
    uint64_t strides[2] = {(uint64_t)D * sizeof(bf16),
                           (uint64_t)HEADS * D * sizeof(bf16)};
    uint32_t box[3] = {64, (uint32_t)G, (uint32_t)BQ};
    uint32_t estr[3] = {1, 1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &tma.desc_q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
        const_cast<void*>(reinterpret_cast<const void*>(p.q)), sizes, strides, box, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
  }
#endif

  constexpr size_t SMEM_BYTES = sizeof(SharedMemoryPlan) + 1024;  // align slack
  static bool attr_done = false;
  if (!attr_done) {
    cudaError_t err = cudaFuncSetAttribute(
        msa_cute_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(err));
    attr_done = true;
  }
  dim3 grid(total_qblk, KVH);
  msa_cute_prefill_kernel<<<grid, NUM_THREADS, SMEM_BYTES,
                            at::cuda::getCurrentCUDAStream()>>>(p, tma);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &msa_cute_prefill_forward,
        "MSA M3 sparse prefill main — SM90 CuTe v2 vLLM port (per-rank M=128 "
        "bq8; TMA+warp-spec+fp8 QK & PV wgmma; V smem-transpose + bar_v_copied "
        "mbarrier; unified KV + block_table + S3 on-device; pure-launch)");
  m.attr("q_tma") = (int)MSA_Q_TMA;
  m.attr("smem_bytes") = (int)(sizeof(msa::SharedMemoryPlan) + 1024);
}
