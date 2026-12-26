#include <atomic>
#include "common.cuh"
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "../ggml-turboquant-nc.h"
#include "ggml-remote-attn-trace.h"
#include "turboquant-nc-view.h"
#include "fattn-kvarn-dispatch.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-mma-kvarn-case-decl.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr,
        uint32_t * active_row_bits, const int active_words,
        const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33, bool trace_overflow) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            const bool emitted = (selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max;
            if (emitted) {
                indices[dst] = i;
            }
            if (active_row_bits != nullptr) {
                const ggml_cuda_thread_mask_t emit_mask = ggml_cuda_ballot((int) emitted);
                if (emit_mask != 0 && lane == 0) {
                    const int word_base = (i0 + (warp*values_per_lane + item)*warp_size) >> 5;
                    if constexpr (warp_size == 32) {
                        atomicOr(&active_row_bits[int64_t(sequence) * active_words + word_base], uint32_t(emit_mask));
                    } else {
                        const uint32_t lo = uint32_t(emit_mask);
                        const uint32_t hi = uint32_t(uint64_t(emit_mask) >> 32);
                        if (lo != 0) {
                            atomicOr(&active_row_bits[int64_t(sequence) * active_words + word_base + 0], lo);
                        }
                        if (hi != 0) {
                            atomicOr(&active_row_bits[int64_t(sequence) * active_words + word_base + 1], hi);
                        }
                    }
                }
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
        if (trace_overflow && row_count > n_kv_max) {
            printf("QSA union overflow: seq=%d query=%d width=%d union=%d limit=%d\n",
                    sequence, q0, ncols1, row_count, n_kv_max);
        }
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask_active(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts,
        uint32_t * active_row_bits, int32_t n_queries, int32_t ncols1,
        int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, active_row_bits, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int active_words = (int(mask->ne[0]) + 31) / 32;
    if (active_row_bits != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(active_row_bits, 0, size_t(mask->ne[3]) * active_words * sizeof(uint32_t), stream));
    }
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    static const bool trace = [] {
        const char * env = std::getenv("LLAMA_QSA_FA_TRACE");
        return env && strcmp(env, "1") == 0;
    }();
    if (trace && ggml_remote_attn_trace_enabled()) {
        auto e = ggml_remote_attn_trace_identity("strata_fa_sparse_mask", mask);
        e.begin_us = e.end_us = ggml_time_us();
        e.nq = n_queries;
        e.flags = ncols1;
        e.value = n_kv_max;
        e.bytes = int64_t(n_queries)*mask->ne[3]*mask->ne[0]*sizeof(half);
        ggml_remote_attn_trace_record(&e);
    }
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts,
        active_row_bits, active_words,
        int(mask->ne[0]), n_queries, n_kv_max, s31, s33, trace);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
    ggml_cuda_flash_attn_ext_compact_mask_active(mask, indices, counts, nullptr, n_queries, ncols1, n_kv_max, stream);
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // Q8_0 can be dequantized per gathered row by the MMA kernel. Only the
    // D=256, ncols2=8 instances exist, and only on Ampere+ where the wide
    // ncols1=8 sparse kernel is compiled. Other Q8_0 geometries keep the
    // historical dense-F16-conversion sparse path.
    const bool q8_direct = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 &&
        K->ne[0] == 256 && V->ne[0] == 256 && ncols2 == 8;
    if (q8_direct) {
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
                K->ne[1] % FATTN_KQ_STRIDE != 0 || Q->ne[2] % K->ne[2] != 0 ||
                Q->ne[2]/K->ne[2] <= 4 ||
                !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(256, 256, ncols1, 8)) {
            return false;
        }
    }

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    // Q8_0 halves the bytes per gathered row, so a 1x gather bound is already
    // favorable; F16 keeps the original conservative 2x bound.
    const int64_t min_kv = q8_direct ? std::max<int64_t>(4096, n_gather + 1) :
        std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= min_kv;
#endif // !defined(GGML_USE_MUSA)
}

// Mirror ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2/_ncols1 and the
// get_best_fattn_kernel GQA eligibility checks, so buffer planning disables the
// dense F16 conversion exactly when the Q8_0 sparse kernel is going to run.
// A false positive here leaves the dense kernel without its conversion
// buffer, so every fallback must be reproduced, not approximated.
static bool ggml_cuda_flash_attn_ext_uses_sparse_q8(const int device, const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 || K->ne[0] != 256 || V->ne[0] != 256) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (!mask || max_bias != 0.0f || logit_softcap != 0.0f ||
            Q->ne[2] % K->ne[2] != 0 || Q->ne[2]/K->ne[2] <= 4) {
        return false;
    }

    // switch_ncols2 reaches ncols2=8 only through the GQA-optimized path,
    // which also rejects non-16-byte row strides of any non-quantized operand.
    bool use_gqa_opt = K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    if (!use_gqa_opt) {
        return false;
    }

    // switch_ncols1 for ncols2 = 8. The sparse branch is tried first: up to
    // one full dense tile (Q->ne[1] <= 32/ncols2) it gathers the union with
    // ncols1=1, so that case is sparse whenever shall_use_sparse(1, 8) holds.
    // Above that the wide ncols1=8 kernel is used, except on a Turing-compiled
    // binary, where switch_ncols1 falls back to the dense ncols1=4 case.
    const bool narrow = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(256, 256, 1, 8) &&
        ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
    const bool wide = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(256, 256, 8, 8) &&
        ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 8, 8);

    if (Q->ne[1] <= 32/8) {
        return narrow;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) {
        return false;
    }
    return wide;
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5] && dst->src[5]->type == GGML_TYPE_I32 ? dst->src[5] : nullptr;

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_fattn_native_q4_ada(ctx.device, dst)) {
        static const bool trace = std::getenv("GGML_CUDA_FA_Q4_TRACE") != nullptr;
        static std::atomic_flag traced = ATOMIC_FLAG_INIT;
        if (trace && !traced.test_and_set()) {
            std::fprintf(stderr, "CUDA native Q4 MMA active\n");
        }
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
        return;
    }

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(512, type_K_case, type_V_case)

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
// Enumerates the full Bee cache-type matrix; the GGML_CUDA_FA_<K>_<V> gates from
// GGML_CUDA_FA_QUANTS select the compiled subset and the rest falls back to f16.
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16   , F16)
    FATTN_VEC_CASES_ALL_D(F16   , BF16)
    FATTN_VEC_CASES_ALL_D(F16   , Q8_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q6_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q6_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q5_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q5_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q4_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q4_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q3_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q3_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q2_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q2_0S)


    FATTN_VEC_CASES_ALL_D(BF16  , F16)
    FATTN_VEC_CASES_ALL_D(BF16  , BF16)
    FATTN_VEC_CASES_ALL_D(BF16  , Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q6_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q6_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q3_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q3_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q2_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q8_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q8_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q6_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q6_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q6_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q6_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q5_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q5_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q5_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q5_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q4_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q4_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q4_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q4_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q3_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q3_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q3_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q3_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q2_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q2_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q2_0S , F16)
    FATTN_VEC_CASES_ALL_D(Q2_0S , BF16)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q2_0S)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)
    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q6_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q6_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q3_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q3_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q2_0S)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q2_1)
    FATTN_VEC_CASES_ALL_D(Q6_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q6_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q3_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q3_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q2_0S, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q2_1, F8_E4M3)

    return nullptr;
}

static ggml_type ggml_cuda_fattn_canonical_kv_type(ggml_type type) {
    return type == GGML_TYPE_F32 ? GGML_TYPE_F16 : type;
}

static bool ggml_cuda_fattn_kv_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        case GGML_TYPE_SAW_INT4:
        case GGML_TYPE_TQNC_K:
        case GGML_TYPE_TQNC_V:
#endif
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q6_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_1:
        case GGML_TYPE_Q3_0:
        case GGML_TYPE_Q2_1:
        case GGML_TYPE_Q2_0S:
        case GGML_TYPE_IQ4_NL: // converted to F16; no native vector pair
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static bool ggml_cuda_fattn_pair_compiled(ggml_type type_K, ggml_type type_V) {
    return ggml_cuda_get_fattn_vec_case(128, type_K, type_V) != nullptr;
}

bool ggml_cuda_fa_pair_compiled(ggml_type type_K, ggml_type type_V) {
    return ggml_cuda_fattn_pair_compiled(type_K, type_V);
}

bool ggml_cuda_flash_attn_ext_tail_supported(
        ggml_type body_k, ggml_type body_v, ggml_type tail_k, ggml_type tail_v, int64_t d_k, int64_t d_v) {
    // These bodies dequantize back to the original domain before attention;
    // the separate F16 tail is already in that same domain.
    const bool custom_body =
        (body_k == GGML_TYPE_SAW_INT4 && body_v == GGML_TYPE_SAW_INT4) ||
        (body_k == GGML_TYPE_TQNC_K && body_v == GGML_TYPE_TQNC_V);
    if (!custom_body && (body_k == GGML_TYPE_SAW_INT4 || body_v == GGML_TYPE_SAW_INT4 ||
            body_k == GGML_TYPE_TQNC_K || body_k == GGML_TYPE_TQNC_V ||
            body_v == GGML_TYPE_TQNC_K || body_v == GGML_TYPE_TQNC_V)) return false;
    if (custom_body) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        return d_k == 256 && d_v == 256 && tail_k == GGML_TYPE_F16 && tail_v == GGML_TYPE_F16;
#else
        return false;
#endif
    }
    const bool body_supported = ggml_cuda_fattn_pair_compiled(body_k, body_v) ||
        (body_k == GGML_TYPE_IQ4_NL && body_v == GGML_TYPE_IQ4_NL);
    return body_supported &&
        (tail_k == GGML_TYPE_F16 || tail_k == GGML_TYPE_BF16) &&
        (tail_v == GGML_TYPE_F16 || tail_v == GGML_TYPE_BF16) &&
        ggml_cuda_fattn_pair_compiled(tail_k, tail_v) &&
        d_k > 0 && d_k <= 512 && d_v > 0 && d_v <= 512;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// Internal hint used by the compact exact-tail pass. On pre-Ada tensor-core
// GPUs, q=1 BF16 attention otherwise converts the complete K/V source to F16
// on every token even though the compiled vector kernel consumes BF16
// directly. The hint is applied only after the tail wrapper has produced an
// aligned, contiguous pass that satisfies the ordinary vector eligibility
// contract below.
static constexpr int GGML_CUDA_FATTN_OP_PARAM_FORCE_VEC = GGML_FLASH_ATTN_EXT_OP_PARAM_CUDA_FORCE_VEC;

// Quantized attention must be able to materialize a strided cache view safely.
// View offsets are in packed blocks relative to the owning tensor, not relative
// to the absolute device address.
static bool ggml_cuda_block_tensor_valid(
        const ggml_tensor * t, ggml_type type, size_t block_bytes, size_t alignment) {
    if (!t || t->type != type || t->nb[0] != block_bytes) return false;
    size_t span;
    if (!ggml_cuda_tqnc_span(t, span) ||
            (t->data && (uintptr_t(t->data) % alignment ||
                         span - 1 > UINTPTR_MAX - uintptr_t(t->data)))) return false;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % block_bytes) return false;
    }
    const ggml_tensor * base = t;
    size_t offset = 0;
    int depth = 0;
    while (base->view_src) {
        if (++depth > 128 || base->view_offs > SIZE_MAX - offset) return false;
        offset += base->view_offs;
        base = base->view_src;
    }
    size_t base_span;
    if (base->type != type || offset % block_bytes ||
            !ggml_cuda_tqnc_span(base, base_span) || offset > base_span || span > base_span - offset) return false;
    if (base->data && t->data) {
        const uintptr_t addr = uintptr_t(base->data);
        if (offset > UINTPTR_MAX - addr || uintptr_t(t->data) != addr + offset) return false;
    }
    return true;
}

static bool ggml_cuda_q4_lse_tensor_valid(const ggml_tensor * t) {
    return ggml_cuda_block_tensor_valid(t, GGML_TYPE_Q4_0, sizeof(block_q4_0), alignof(block_q4_0));
}

// Narrow initial contract: Qwen35's D256/GQA6 single-sequence split cache.
// Larger/other geometries stay rejected until their LSE paths are qualified.
static bool ggml_cuda_q4_lse_geometry_supported(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT) return false;
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * lse = ggml_flash_attn_ext_get_lse_out(dst);
    if (!q || !k || !v || !mask || !lse || q->type != GGML_TYPE_F32 ||
            q->ne[0] != 256 || q->ne[1] <= 0 || q->ne[1] > 256 || q->ne[2] != 24 || q->ne[3] != 1 ||
            q->nb[0] != sizeof(float) || !ggml_cuda_tqnc_tensor_valid(q) ||
            !ggml_cuda_q4_lse_tensor_valid(k) || !ggml_cuda_q4_lse_tensor_valid(v) ||
            k->ne[0] != 256 || k->ne[1] <= 0 || k->ne[1] % FATTN_KQ_STRIDE != 0 ||
            k->ne[2] != 4 || k->ne[3] != 1 || !ggml_are_same_shape(k, v) ||
            mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(ggml_fp16_t) ||
            mask->ne[0] != k->ne[1] || mask->ne[1] != q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            !ggml_cuda_tqnc_tensor_valid(mask) || dst->type != GGML_TYPE_F32 ||
            dst->ne[0] != 256 || dst->ne[1] != 24 || dst->ne[2] != q->ne[1] || dst->ne[3] != 1 ||
            !ggml_is_contiguous(dst) || !ggml_cuda_tqnc_tensor_valid(dst) ||
            lse->type != GGML_TYPE_F32 || lse->ne[0] != 24 || lse->ne[1] != q->ne[1] ||
            lse->ne[2] != 1 || lse->ne[3] != 1 || !ggml_is_contiguous(lse) ||
            !ggml_cuda_tqnc_tensor_valid(lse) ||
            ggml_get_op_params_i32(dst, GGML_CUDA_FATTN_OP_PARAM_FORCE_VEC) != 0) return false;
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (q->nb[i] > INT32_MAX || mask->nb[i] > INT32_MAX ||
                (i < 3 && (k->nb[i] > INT32_MAX || v->nb[i] > INT32_MAX))) return false;
    }
    const bool same_storage = v->view_src &&
        (v->view_src == k || (v->view_src == k->view_src && v->view_offs == k->view_offs));
    if (same_storage) {
        if (v->view_src == k && v->view_offs != 0) return false;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) if (k->nb[i] != v->nb[i]) return false;
    }
    return true;
}

bool ggml_cuda_fattn_native_q4_ada(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#else
    static const char * env = std::getenv("GGML_CUDA_FA_Q4_ADA");
    if (!env || std::atoi(env) == 0 || ggml_cuda_batch_invariant() ||
        ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_ADA_LOVELACE ||
        !dst || dst->op != GGML_OP_FLASH_ATTN_EXT || ggml_flash_attn_ext_has_lse_out(dst) ||
        ggml_get_op_params_i32(dst, GGML_CUDA_FATTN_OP_PARAM_FORCE_VEC) ||
        ggml_get_op_params_i32(dst, 4) != 0) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!q || !k || !v || !mask || q->type != GGML_TYPE_F32 || q->ne[0] != 256 ||
        q->ne[1] != 1 || q->ne[2] != 24 || q->ne[3] != 1 ||
        k->ne[0] != 256 || k->ne[1] < 8192 || k->ne[1] % FATTN_KQ_STRIDE != 0 ||
        k->ne[2] != 4 || k->ne[3] != 1 || !ggml_are_same_shape(k, v) ||
        !ggml_cuda_block_tensor_valid(k, GGML_TYPE_Q4_0, sizeof(block_q4_0), 4) ||
        !ggml_cuda_block_tensor_valid(v, GGML_TYPE_Q4_0, sizeof(block_q4_0), 4) ||
        mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[1] < 1 ||
        mask->ne[2] != 1 || mask->ne[3] != 1 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dst) || v->view_src == k ||
        (v->view_src && v->view_src == k->view_src && v->view_offs == k->view_offs)) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (q->nb[i] % 16 || mask->nb[i] % 16 || k->nb[i] % 4 || v->nb[i] % 4 ||
            q->nb[i] > INT32_MAX || mask->nb[i] > INT32_MAX ||
            k->nb[i] > INT32_MAX || v->nb[i] > INT32_MAX) {
            return false;
        }
    }
    float max_bias, softcap;
    memcpy(&max_bias, reinterpret_cast<const char *>(dst->op_params) + sizeof(float), sizeof(float));
    memcpy(&softcap, reinterpret_cast<const char *>(dst->op_params) + 2*sizeof(float), sizeof(float));
    return max_bias == 0.0f && softcap == 0.0f;
#endif
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5] && dst->src[5]->type == GGML_TYPE_I32 ? dst->src[5] : nullptr;

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const bool iq4 = K->type == GGML_TYPE_IQ4_NL || V->type == GGML_TYPE_IQ4_NL;
    const bool saw = K->type == GGML_TYPE_SAW_INT4 || V->type == GGML_TYPE_SAW_INT4;
    const bool tqnc = K->type == GGML_TYPE_TQNC_K || K->type == GGML_TYPE_TQNC_V ||
                      V->type == GGML_TYPE_TQNC_K || V->type == GGML_TYPE_TQNC_V;
    const bool q4_lse = K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0 &&
                        ggml_flash_attn_ext_has_lse_out(dst);
    if (q4_lse && !ggml_cuda_q4_lse_geometry_supported(dst)) return BEST_FATTN_KERNEL_NONE;
    if ((K->type == GGML_TYPE_IQ4_NL) != (V->type == GGML_TYPE_IQ4_NL)) {
        return BEST_FATTN_KERNEL_NONE;
    }
    if (iq4 || saw) {
        const bool reused_view = V->view_src &&
                (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
        if (iq4 && K->ne[0] == 576 && !reused_view) return BEST_FATTN_KERNEL_NONE;
        if (reused_view) {
            if (V->view_src == K && V->view_offs != 0) return BEST_FATTN_KERNEL_NONE;
            for (int i = 1; i < GGML_MAX_DIMS; ++i) {
                if (K->nb[i] != V->nb[i]) return BEST_FATTN_KERNEL_NONE;
            }
        }
    }
    if (iq4) {
        const size_t block_size = ggml_type_size(GGML_TYPE_IQ4_NL);
        if (K->nb[0] != block_size || V->nb[0] != block_size) return BEST_FATTN_KERNEL_NONE;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (K->nb[i] % block_size || V->nb[i] % block_size) return BEST_FATTN_KERNEL_NONE;
        }
    }
    if (tqnc) {
        if (K->type != GGML_TYPE_TQNC_K || V->type != GGML_TYPE_TQNC_V ||
                K->ne[0] != GGML_TQNC_DIM || V->ne[0] != GGML_TQNC_DIM ||
                K->nb[0] != sizeof(ggml_tqnc_key) || V->nb[0] != sizeof(ggml_tqnc_value) ||
                Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) || !ggml_cuda_tqnc_tensor_valid(Q) ||
                !ggml_cuda_tqnc_tensor_valid(K) || !ggml_cuda_tqnc_tensor_valid(V) ||
                !ggml_cuda_tqnc_tensor_valid(KQV) || !ggml_is_contiguous(KQV) || KQV->src[4] ||
                (mask && (mask->type != GGML_TYPE_F16 || !ggml_cuda_tqnc_tensor_valid(mask) ||
                          !ggml_is_contiguous(mask) || mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1])) ||
                (V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs)))) {
            return BEST_FATTN_KERNEL_NONE;
        }
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (K->ne[i] != V->ne[i]) return BEST_FATTN_KERNEL_NONE;
        }
        if (Q->ne[0] != K->ne[0] || Q->ne[3] != K->ne[3] || Q->ne[2] % K->ne[2] != 0 ||
                KQV->ne[0] != V->ne[0] || KQV->ne[1] != Q->ne[2] ||
                KQV->ne[2] != Q->ne[1] || KQV->ne[3] != Q->ne[3] ||
                (mask && (mask->ne[2] != 1 || Q->ne[3] % mask->ne[3] != 0))) return BEST_FATTN_KERNEL_NONE;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (K->nb[i] % sizeof(ggml_tqnc_key) || V->nb[i] % sizeof(ggml_tqnc_value) ||
                    Q->nb[i] % sizeof(float)) {
                return BEST_FATTN_KERNEL_NONE;
            }
        }
    }
    if (saw) {
        if (K->type != GGML_TYPE_SAW_INT4 || V->type != GGML_TYPE_SAW_INT4 ||
                K->ne[0] != QK_SAW_INT4 || V->ne[0] != QK_SAW_INT4 ||
                K->nb[0] != sizeof(block_saw_int4_ggml) || V->nb[0] != sizeof(block_saw_int4_ggml)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (K->nb[i] % sizeof(block_saw_int4_ggml) || V->nb[i] % sizeof(block_saw_int4_ggml)) {
                return BEST_FATTN_KERNEL_NONE;
            }
        }
    }

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile and vec kernels implement the indexed bias, the mma kernel does not
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        for (int i = 6; i < GGML_MAX_SRC; ++i) {
            if (dst->src[i]) {
                return BEST_FATTN_KERNEL_NONE;
            }
        }
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    if (ggml_cuda_fattn_native_q4_ada(device, dst)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // Asymmetric head sizes (e.g. 192->128, 320->256, 576->512) have no vec instance (DKQ != DV); force them onto MMA.
    const bool can_use_vector_kernel =
        ggml_cuda_fattn_pair_compiled(K->type, V->type) &&
        Q->ne[0] == V->ne[0] &&
        Q->ne[0] <= 512 && Q->ne[0] % 64 == 0 &&
        K->ne[1] % FATTN_KQ_STRIDE == 0;

    const bool force_vector_kernel =
        ggml_get_op_params_i32(KQV, GGML_CUDA_FATTN_OP_PARAM_FORCE_VEC) != 0;
    if (q4_lse) {
        // Vector Q4 does not publish final softmax metadata. Force the MMA
        // materialization path, including when the query batch is 1 or 2.
        return turing_mma_available(cc) ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }
    if (force_vector_kernel && turing_mma_available(cc) &&
            can_use_vector_kernel && Q->ne[1] == 1 && Q->ne[3] == 1) {
        return BEST_FATTN_KERNEL_VEC;
    }

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            // batch-invariant mode: the same (vector) kernel for up to 8 queries, so a token verified in a
            // speculative batch attends with the same arithmetic as a token decoded alone (the whole-model
            // guarantee is 1 to 4 queries, see ggml_cuda_batch_invariant)
            if (ggml_cuda_batch_invariant() && Q->ne[1] <= 8 && Q->ne[3] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4
                const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                    ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                    ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!ggml_cuda_flash_attn_ext_uses_sparse_q8(device, dst)) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1 &&
                    !ggml_cuda_flash_attn_ext_uses_sparse_q8(device, dst)) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

static bool ggml_cuda_saw_lse_supported(int device, const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * lse = ggml_flash_attn_ext_get_lse_out(dst);
    const bool compatible = k && v &&
        ((k->type == GGML_TYPE_SAW_INT4 && v->type == GGML_TYPE_SAW_INT4) ||
         (k->type == GGML_TYPE_TQNC_K && v->type == GGML_TYPE_TQNC_V) ||
         (k->type == GGML_TYPE_Q4_0 && v->type == GGML_TYPE_Q4_0 &&
          ggml_cuda_q4_lse_geometry_supported(dst)));
    if (!q || !k || !v || !lse || !compatible ||
            q->ne[0] != QK_SAW_INT4 || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
            lse->type != GGML_TYPE_F32 || lse->ne[0] != q->ne[2] ||
            lse->ne[1] != q->ne[1] || lse->ne[2] != q->ne[3] || lse->ne[3] != 1 ||
            !ggml_is_contiguous(lse) || (k->type == GGML_TYPE_TQNC_K && !ggml_cuda_tqnc_tensor_valid(lse))) {
        return false;
    }
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    return ggml_cuda_get_best_fattn_kernel(device, dst) == BEST_FATTN_KERNEL_MMA_F16;
}

static __global__ void ggml_cuda_saw_meta_to_lse(const float2 * meta, float * lse, int64_t n) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) {
        const float2 m = meta[i];
        lse[i] = m.y == 0.0f ? -INFINITY : m.x + logf(m.y);
    }
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];

    if (ggml_cuda_flash_attn_ext_kvarn_uses_views(dst)) {
        // Descriptor-native KVarN does not need materialized F16 K/V buffers,
        // but the upstream MMA kernels still use the fixup workspace placed
        // after the output tensor when attention spans multiple KV batches.
        // Allocation planning can run before backend route selection, so it
        // must be structural and must not assert execution eligibility.
        const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
            ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, false, false);
        return f16_extra.end - (uintptr_t) dst->data;
    }

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            // The sparse Q8_0 kernel consumes the packed cache directly; every
            // other MMA case still needs the dense F16 conversion buffers.
            if (!ggml_cuda_flash_attn_ext_uses_sparse_q8(device, dst) && !ggml_cuda_fattn_native_q4_ada(device, dst)) {
                need_f16_K = true;
                need_f16_V = true;
            }
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

static void ggml_cuda_flash_attn_ext_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (ggml_cuda_get_best_fattn_kernel(ctx.device, dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

#include "fattn-tail.cuh"
static int g_kdisc_seen = 0;

// The first custom-body tail implementation is limited to the tested
// single-sequence Qwen35 geometry. Validate the actual operands before the
// wrapper constructs packed temporary views or launches any GPU work.
static bool ggml_cuda_custom_tail_geometry_supported(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2] || !dst->src[3] ||
            !dst->src[5] || !dst->src[6] || !dst->src[7] || !dst->src[8] || !dst->src[9]) return false;
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * kt = dst->src[5];
    const ggml_tensor * vt = dst->src[6];
    const ggml_tensor * mt = dst->src[7];
    const ggml_tensor * qo = dst->src[8];
    const ggml_tensor * rd = dst->src[9];
    const bool saw = k->type == GGML_TYPE_SAW_INT4 && v->type == GGML_TYPE_SAW_INT4;
    const bool nc = k->type == GGML_TYPE_TQNC_K && v->type == GGML_TYPE_TQNC_V;
    const auto valid_half = [](const ggml_tensor * t) {
        if (!t || t->type != GGML_TYPE_F16 || t->nb[0] != sizeof(ggml_fp16_t) ||
                !ggml_cuda_tqnc_tensor_valid(t)) return false;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) if (t->nb[i] % sizeof(ggml_fp16_t)) return false;
        return true;
    };
    const auto valid_i32 = [](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_I32 && ggml_is_contiguous(t) && ggml_cuda_tqnc_tensor_valid(t);
    };
    if ((!saw && !nc) || q->type != GGML_TYPE_F32 || q->nb[0] != sizeof(float) ||
            q->ne[0] != 256 || q->ne[1] <= 0 || q->ne[1] > 256 || q->ne[2] != 24 || q->ne[3] != 1 ||
            !ggml_cuda_tqnc_tensor_valid(q) || k->ne[0] != 256 || k->ne[1] <= 0 || k->ne[1] > INT32_MAX ||
            k->ne[1] % FATTN_KQ_STRIDE != 0 || k->ne[2] != 4 || k->ne[3] != 1 ||
            !ggml_are_same_shape(k, v) || dst->type != GGML_TYPE_F32 ||
            dst->ne[0] != 256 || dst->ne[1] != 24 || dst->ne[2] != q->ne[1] || dst->ne[3] != 1 ||
            !ggml_is_contiguous(dst) || !ggml_cuda_tqnc_tensor_valid(dst) || dst->src[4] ||
            !valid_half(mask) || mask->ne[0] != k->ne[1] || mask->ne[1] != q->ne[1] ||
            mask->ne[2] != 1 || mask->ne[3] != 1 ||
            !valid_half(kt) || !valid_half(vt) || !valid_half(mt) ||
            kt->ne[0] != 256 || vt->ne[0] != 256 || kt->ne[2] != 4 || vt->ne[2] != 4 ||
            kt->ne[3] != 1 || vt->ne[3] != 1 || kt->ne[1] != vt->ne[1] ||
            mt->ne[0] <= 0 || mt->ne[0] > 512 || mt->ne[1] != q->ne[1] ||
            mt->ne[2] != 1 || mt->ne[3] != 1 || !valid_i32(qo) || !valid_i32(rd) ||
            qo->ne[0] != q->ne[1] || qo->ne[1] != 1 ||
            rd->ne[0] < 6 + mt->ne[0] || rd->ne[0] - 6 - mt->ne[0] > 512 || rd->ne[1] != 1 ||
            ggml_get_op_params_i32(dst, GGML_FLASH_ATTN_EXT_OP_PARAM_TAIL_BODYLESS) != 0) return false;
    if (saw) {
        if (!ggml_cuda_block_tensor_valid(k, GGML_TYPE_SAW_INT4,
                                         sizeof(block_saw_int4_ggml), alignof(block_saw_int4_ggml)) ||
            !ggml_cuda_block_tensor_valid(v, GGML_TYPE_SAW_INT4,
                                         sizeof(block_saw_int4_ggml), alignof(block_saw_int4_ggml))) return false;
    } else {
        if (!ggml_cuda_tqnc_tensor_valid(k) || !ggml_cuda_tqnc_tensor_valid(v)) return false;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (k->nb[i] % sizeof(ggml_tqnc_key) || v->nb[i] % sizeof(ggml_tqnc_value)) return false;
        }
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) if (q->nb[i] % sizeof(float)) return false;
    const ggml_tensor * kc = dst->src[10];
    const ggml_tensor * vc = dst->src[11];
    if ((kc == nullptr) != (vc == nullptr)) return false;
    if (kc && (!valid_half(kc) || !valid_half(vc) || kc->ne[0] != 256 || vc->ne[0] != 256 ||
               kc->ne[1] != vc->ne[1] || kc->ne[2] != 4 || vc->ne[2] != 4 ||
               kc->ne[1] > 256 || kc->ne[3] != 1 || vc->ne[3] != 1)) return false;
    if (kt->ne[1] > 1024) return false;
    if (kt->ne[1] + (kc ? kc->ne[1] : 0) < mt->ne[0]) return false;
    const ggml_tensor * lse = ggml_flash_attn_ext_get_lse_out(dst);
    if (lse && (lse->type != GGML_TYPE_F32 || lse->ne[0] != 24 || lse->ne[1] != q->ne[1] ||
                lse->ne[2] != 1 || lse->ne[3] != 1 || !ggml_is_contiguous(lse) ||
                !ggml_cuda_tqnc_tensor_valid(lse))) return false;
    float scale = 0, max_bias = 0, softcap = 0;
    ggml_flash_attn_ext_get_alibi_params(dst, &scale, &max_bias, &softcap);
    if (!std::isfinite(scale) || scale <= 0 || max_bias != 0 || softcap != 0) return false;
    return true;
}

static bool ggml_cuda_flash_attn_ext_tail_pass_supported(int device, const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2] || !dst->src[3] ||
            !dst->src[5] || !dst->src[6] || !dst->src[7] || !dst->src[8] || !dst->src[9]) {
        return false;
    }
    const ggml_tensor * qo = dst->src[8];
    const ggml_tensor * rd = dst->src[9];
    const ggml_tensor * kt = dst->src[5];
    const ggml_tensor * vt = dst->src[6];
    const ggml_tensor * kt_current = dst->src[10];
    const ggml_tensor * vt_current = dst->src[11];
    const int64_t tail_stride = dst->src[7]->ne[0];
    if (tail_stride <= 0) return false;
    const int64_t compute_stride = ggml_cuda_tail_compute_stride(tail_stride);
    const int64_t body_map_offset = 6 + tail_stride;
    if (qo->type != GGML_TYPE_I32 || rd->type != GGML_TYPE_I32 ||
            kt->ne[0] != dst->src[0]->ne[0] || vt->ne[0] != dst->ne[0] ||
            kt->ne[2] != dst->src[1]->ne[2] || vt->ne[2] != dst->src[2]->ne[2] ||
            qo->ne[0] <= 0 || qo->ne[1] <= 0 ||
            rd->ne[0] < body_map_offset || rd->ne[1] != qo->ne[1]) {
        return false;
    }
    if ((kt_current == nullptr) != (vt_current == nullptr)) {
        return false;
    }
    if (kt_current != nullptr &&
            (kt_current->type != kt->type || vt_current->type != vt->type ||
             kt_current->ne[0] != kt->ne[0] || vt_current->ne[0] != vt->ne[0] ||
             kt_current->ne[1] != vt_current->ne[1] ||
             kt_current->ne[2] != kt->ne[2] || vt_current->ne[2] != vt->ne[2] ||
             kt_current->ne[3] != 1 || vt_current->ne[3] != 1 ||
             kt->ne[1] + kt_current->ne[1] < tail_stride)) {
        return false;
    }
    ggml_tensor q = *dst->src[0];
    ggml_cuda_tail_make_contiguous(q, q.ne[0], qo->ne[0], q.ne[2], qo->ne[1], sizeof(float));
    ggml_tensor k = *kt;
    ggml_cuda_tail_make_contiguous(k, k.ne[0], compute_stride, k.ne[2], qo->ne[1], ggml_type_size(k.type));
    ggml_tensor v = *vt;
    ggml_cuda_tail_make_contiguous(v, v.ne[0], compute_stride, v.ne[2], qo->ne[1], ggml_type_size(v.type));
    ggml_tensor mask = *dst->src[7];
    ggml_cuda_tail_make_contiguous(mask, compute_stride, qo->ne[0], 1, qo->ne[1], sizeof(half));
    ggml_tensor pass = *dst;
    pass.src[0] = &q;
    pass.src[1] = &k;
    pass.src[2] = &v;
    pass.src[3] = &mask;
    pass.src[4] = nullptr;
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        pass.src[i] = nullptr;
    }
    // The packed internal pass must not inherit the parent's output LSE.
    ggml_flash_attn_ext_set_lse_out(&pass, nullptr);
    ggml_cuda_tail_make_contiguous(pass, pass.ne[0], pass.ne[1], qo->ne[0], qo->ne[1], sizeof(float));
    // Compact decode tails up to two native KVarN groups use the direct
    // indexed-small kernel
    // below, so they do not need to satisfy the padded upstream FA geometry.
    // This matters for D512, whose generic FA route requires a 256-token KV
    // stride even though the direct exact-tail kernel supports 128 tokens.
    if (tail_stride > 256 &&
            ggml_cuda_get_best_fattn_kernel(device, &pass) == BEST_FATTN_KERNEL_NONE) {
        return false;
    }
    if (ggml_cuda_flash_attn_ext_kvarn_uses_views(dst)) {
        return rd->ne[0] == body_map_offset &&
            ggml_cuda_flash_attn_ext_kvarn_supported(device, dst);
    }
    if (rd->ne[0] > body_map_offset) {
        const int64_t body_stride = rd->ne[0] - body_map_offset;
        ggml_tensor kb = *dst->src[1];
        ggml_cuda_tail_make_contiguous_type(kb, kb.ne[0], body_stride, kb.ne[2], qo->ne[1]);
        ggml_tensor vb = *dst->src[2];
        ggml_cuda_tail_make_contiguous_type(vb, vb.ne[0], body_stride, vb.ne[2], qo->ne[1]);
        ggml_tensor mb = *dst->src[3];
        ggml_cuda_tail_make_contiguous(mb, body_stride, qo->ne[0], 1, qo->ne[1], sizeof(half));
        ggml_tensor body = pass;
        body.src[1] = &kb;
        body.src[2] = &vb;
        body.src[3] = &mb;
        body.src[4] = dst->src[4];
        return ggml_cuda_get_best_fattn_kernel(device, &body) != BEST_FATTN_KERNEL_NONE;
    }
    const bool tail_bodyless = ggml_get_op_params_i32(
        dst, GGML_FLASH_ATTN_EXT_OP_PARAM_TAIL_BODYLESS) != 0;
    if (!tail_bodyless) {
        ggml_tensor body = *dst;
        for (int i = 5; i < GGML_MAX_SRC; ++i) {
            body.src[i] = nullptr;
        }
        ggml_flash_attn_ext_set_lse_out(&body, nullptr);
        return ggml_cuda_get_best_fattn_kernel(device, &body) != BEST_FATTN_KERNEL_NONE;
    }
    return true;
}

// Number of valid KDISC tail-merge records read in this process (-1 = missing),
// so the fixture can fail the diagnostic as INCOMPLETE instead of passing.
extern "C" int ggml_cuda_kdisc_rec_count(void) { return g_kdisc_seen; }

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);

    const bool has_exact_tail = dst->src[5] != nullptr &&
        (dst->src[5]->type == GGML_TYPE_F32 || dst->src[5]->type == GGML_TYPE_F16 || dst->src[5]->type == GGML_TYPE_BF16) &&
        dst->src[6] != nullptr && dst->src[7] != nullptr && dst->src[8] != nullptr && dst->src[9] != nullptr;
    const bool uses_kvarn = ggml_cuda_flash_attn_ext_kvarn_uses_views(dst);
    GGML_ASSERT(ggml_validate_flash_attn_ext_indexed_bias(dst));
    if (uses_kvarn && (ggml_flash_attn_ext_has_bias(dst) || (dst->src[5] && dst->src[5]->type == GGML_TYPE_I32))) {
        GGML_ABORT("KVarN FlashAttention does not support indexed bias or row lists");
    }
    const bool portable_kvarn_tail = uses_kvarn && has_exact_tail &&
        ggml_cuda_flash_attn_ext_kvarn_direct_tail_supported(ctx.device, dst);
    if (portable_kvarn_tail) {
        if (!ggml_cuda_flash_attn_ext_kvarn(ctx, dst)) {
            GGML_ABORT("unsupported portable KVarN exact-tail FlashAttention route");
        }
        return;
    }
    if (has_exact_tail) {
        // KDISC: record the ACTUAL route selected for a node carrying src[5..9],
        // the descriptor geometry it will consume, and the key counts. This is
        // the dispatch that has to be explained, not the fixture's merge_two.
        if (getenv("F4_RP_KDISC") != nullptr) {
            const ggml_tensor * kt = dst->src[5];
            const ggml_tensor * vt = dst->src[6];
            const ggml_tensor * mt = dst->src[7];
            const ggml_tensor * qo = dst->src[8];
            const ggml_tensor * rd = dst->src[9];
            const ggml_tensor * kb = dst->src[1];
            fprintf(stderr,
                "KDISC-ROUTE uses_kvarn=%d portable_kvarn_tail=%d lse=%d bodyless=%d "
                "q=[%lld,%lld,%lld] k=[%lld,%lld,%lld,%lld] kt=[%lld,%lld,%lld,%lld] "
                "mask_t=[%lld,%lld] qo=[%lld,%lld] rd=[%lld,%lld] "
                "body_keys=%lld tail_keys=%lld route=ggml_cuda_flash_attn_ext_tail\n",
                (int) uses_kvarn, (int) portable_kvarn_tail,
                (int) (ggml_flash_attn_ext_get_lse_out(dst) != nullptr),
                ggml_get_op_params_i32(dst, GGML_FLASH_ATTN_EXT_OP_PARAM_TAIL_BODYLESS) != 0,
                (long long) dst->src[0]->ne[0], (long long) dst->src[0]->ne[1], (long long) dst->src[0]->ne[2],
                (long long) kb->ne[0], (long long) kb->ne[1], (long long) kb->ne[2], (long long) kb->ne[3],
                (long long) kt->ne[0], (long long) kt->ne[1], (long long) kt->ne[2], (long long) kt->ne[3],
                (long long) mt->ne[0], (long long) mt->ne[1],
                (long long) qo->ne[0], (long long) qo->ne[1],
                (long long) rd->ne[0], (long long) rd->ne[1],
                (long long) (kb ? kb->ne[1] : 0),
                (long long) (kt ? kt->ne[1] : 0));
        }
        ggml_cuda_flash_attn_ext_tail(ctx, dst);
        if (getenv("F4_RP_KDISC") != nullptr) {
            cudaStreamSynchronize(ctx.stream());
            ggml_kdisc_rec recs[8];
            int n = -1;
            cudaError_t e1 = cudaMemcpyFromSymbol(recs, g_kdisc_rec, sizeof(recs), 0, cudaMemcpyDeviceToHost);
            cudaError_t e2 = cudaMemcpyFromSymbol(&n, g_kdisc_n, sizeof(int), 0, cudaMemcpyDeviceToHost);
            g_kdisc_seen = (e1 == cudaSuccess && e2 == cudaSuccess) ? n : -1;
            int on = -1; cudaMemcpyFromSymbol(&on, g_kdisc_on, sizeof(int), 0, cudaMemcpyDeviceToHost);
            fprintf(stderr, "KDISC-REC n=%d read_ok=%d,%d dev_flag=%d\n", n,
                    (int)(e1==cudaSuccess), (int)(e2==cudaSuccess), on);
            for (int i = 0; i < n && i < 8; ++i) {
                const ggml_kdisc_rec & r = recs[i];
                fprintf(stderr,
                    "KDISC-REC[%d] marker=%08x iq_p=%d ih=%d ia=%d iq=%d is=%d iqg=%d "
                    "bvalid=%d tvalid=%d | body(max=%.9g norm=%.9g o0=%.9g) "
                    "tail(max=%.9g norm=%.9g o0=%.9g) | m=%.9g wb=%.9g wt=%.9g denom=%.9g "
                    "| out_o0=%.9g out_lse=%.9g\n",
                    i, r.marker, r.iq_packed, r.ih, r.ia, r.iq, r.is, r.iq_global,
                    r.body_valid, r.tail_valid,
                    r.body_max, r.body_norm, r.body_o0,
                    r.tail_max, r.tail_norm, r.tail_o0,
                    r.m, r.wb, r.wt, r.denom, r.out_o0, r.out_lse);
            }
            {
                ggml_kdisc_pre pres[4]; int np = -1;
                cudaError_t e3 = cudaMemcpyFromSymbol(pres, g_kdisc_pre, sizeof(pres), 0, cudaMemcpyDeviceToHost);
                cudaError_t e4 = cudaMemcpyFromSymbol(&np, g_kdisc_np, sizeof(int), 0, cudaMemcpyDeviceToHost);
                fprintf(stderr, "KDISC-PRE-SCORES n=%d read=%d,%d\n", np,
                        (int)(e3==cudaSuccess), (int)(e4==cudaSuccess));
                for (int i = 0; i < np && i < 4; ++i) {
                    const ggml_kdisc_pre & r = pres[i];
                    fprintf(stderr,
                        "KDISC-PRE[%d] marker=%08x n_tail=%d slot0=%d row0=%d "
                        "q=[%.9g,%.9g,%.9g,%.9g] k0=%.9g tail_max_raw=%.9g\n",
                        i, r.marker, r.n_tail, r.slot0, r.row0,
                        r.q[0], r.q[1], r.q[2], r.q[3], r.k0, r.tail_max_raw);
                    // ---- scalar reference from the ACTUAL device bytes ----
                    const ggml_tensor * KT = dst->src[5];   // rotated tail K, F16
                    const ggml_tensor * Q  = dst->src[0];   // Q, F32
                    if (KT && Q && KT->buffer && KT->data && Q->buffer && Q->data) {
                        const size_t kt_bytes = (size_t) ggml_nbytes(KT);
                        const size_t kt_logical = (size_t) (KT->ne[0]*KT->ne[1]*KT->ne[2]*KT->ne[3])
                                                  * ggml_type_size(KT->type);
                        // Q->data is a CUDA device pointer: copy BOTH operands to
                        // the host first and index only the host copies.
                        const size_t q_bytes = (size_t) ggml_nbytes(Q);
                        std::vector<uint8_t> kb(kt_bytes), qb(q_bytes);
                        ggml_backend_tensor_get(KT, kb.data(), 0, kt_bytes);
                        ggml_backend_tensor_get(Q,  qb.data(), 0, q_bytes);
                        const int D = (int) KT->ne[0];
                        const int row = r.row0, hk = r.ih_k;
                        double ref_dot = 0.0;
                        int oob = 0;
                        for (int d = 0; d < D && d < r.d_k; ++d) {
                            const size_t ko = size_t(d)*KT->nb[0] + size_t(row)*KT->nb[1] +
                                              size_t(hk)*KT->nb[2];
                            if (ko + sizeof(ggml_fp16_t) > kb.size()) { ++oob; continue; }
                            const float kv = ggml_fp16_to_fp32(
                                *(const ggml_fp16_t *) (kb.data() + ko));
                            // Q row for iq=0, ih=0, is=0 (strides from the tensor)
                            const size_t qo = size_t(0)*Q->nb[1] + size_t(0)*Q->nb[2] +
                                              size_t(0)*Q->nb[3] + size_t(d)*Q->nb[0];
                            if (qo + sizeof(float) > qb.size()) { ++oob; continue; }
                            const float qv = *(const float *) (qb.data() + qo);
                            ref_dot += double(qv)*double(kv);
                        }
                        const double ref_score = ref_dot*double(r.scale) + double(r.mask0);
                        float sc_scale = 0.f, sc_maxbias = 0.f, sc_softcap = 0.f;
                        ggml_flash_attn_ext_get_alibi_params(dst, &sc_scale, &sc_maxbias, &sc_softcap);
                        const double sc_applied = (sc_softcap != 0.0f)
                            ? double(sc_softcap)*std::tanh(double(r.dot0)*double(r.scale)/double(sc_softcap))
                            : double(r.dot0)*double(r.scale);
                        fprintf(stderr, "KDISC-SOFTCAP scale=%.9g max_bias=%.9g "
                                "logit_softcap=%.9g (bits=%08x) applied_score=%.9g "
                                "rec_scale=%.9g\n",
                                sc_scale, sc_maxbias, sc_softcap,
                                (unsigned) (uint32_t) *(const int32_t *) (dst->op_params + 2),
                                sc_applied, r.scale);
                        fprintf(stderr,
                            "KDISC-DOT[%d] D=%d row=%d hk=%d scale=%.9g | kernel dot0=%.9g "
                            "mask0=%.9g score0=%.9g | scalar dot=%.9g score=%.9g | "
                            "d_dot=%.3e d_score=%.3e oob=%d | kt_bytes=%zu logical=%zu padded=%d "
                            "kt_ne=[%lld,%lld,%lld,%lld] kt_nb=[%zu,%zu,%zu,%zu] q_ne=[%lld,%lld,%lld] "
                            "q_nb=[%zu,%zu,%zu,%zu]\n",
                            i, D, row, hk, r.scale, r.dot0, r.mask0, r.score0,
                            ref_dot, ref_score,
                            std::fabs(double(r.dot0) - ref_dot),
                            std::fabs(double(r.score0) - ref_score), oob,
                            kt_bytes, kt_logical, (int)(kt_bytes != kt_logical),
                            (long long) KT->ne[0], (long long) KT->ne[1],
                            (long long) KT->ne[2], (long long) KT->ne[3],
                            (size_t) KT->nb[0], (size_t) KT->nb[1],
                            (size_t) KT->nb[2], (size_t) KT->nb[3],
                            (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2],
                            (size_t) Q->nb[0], (size_t) Q->nb[1], (size_t) Q->nb[2],
                            (size_t) Q->nb[3]);
                    }
                    fprintf(stderr, "KDISC-SCORES[%d] ", i);
                    for (int j = 0; j < r.n_tail && j < 32; ++j) {
                        fprintf(stderr, "%.9g%s", r.scores[j],
                                (j + 1 < r.n_tail && j + 1 < 32) ? "," : "");
                    }
                    fprintf(stderr, "\n");
                }
                int zp = 0; cudaMemcpyToSymbol(g_kdisc_np, &zp, sizeof(int));
            }
            if (n <= 0 || recs[0].marker != 0xAA55AA51) {
                fprintf(stderr, "KDISC-REC-MISSING expected=1 got=%d marker=%08x -> "
                        "diagnostic INCOMPLETE\n", n, n > 0 ? recs[0].marker : 0);
                g_kdisc_seen = -1;
            }
            int zero = 0;
            cudaMemcpyToSymbol(g_kdisc_n, &zero, sizeof(int));
        }
        return;
    }

    if (uses_kvarn) {
        // runtime twin of the ggml_backend_supports_op gate above
        if (!ggml_cuda_flash_attn_ext_kvarn(ctx, dst)) {
            // Report the exact reason: the graph-time gate and this runtime gate
            // must agree, and a silent GGML_ABORT gives no way to tell which
            // shape/domain combination was refused.
            const ggml_tensor * q = dst->src[0];
            const ggml_tensor * k = dst->src[1];
            const ggml_tensor * v = dst->src[2];
            std::fprintf(stderr,
                "unsupported KVarN CUDA FlashAttention route: "
                "q=[%lld,%lld,%lld,%lld] k=[%lld,%lld,%lld,%lld] v=[%lld,%lld,%lld,%lld] "
                "qtype=%d ktype=%d vtype=%d kvarn_domain=%d exact_tail=%d\n",
                (long long) q->ne[0], (long long) q->ne[1], (long long) q->ne[2], (long long) q->ne[3],
                (long long) k->ne[0], (long long) k->ne[1], (long long) k->ne[2], (long long) k->ne[3],
                (long long) v->ne[0], (long long) v->ne[1], (long long) v->ne[2], (long long) v->ne[3],
                (int) q->type, (int) k->type, (int) v->type,
                dst->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_DOMAIN],
                (int) has_exact_tail);
            GGML_ABORT("unsupported KVarN CUDA FlashAttention route");
        }
        return;
    }

    if (ggml_cuda_saw_lse_supported(ctx.device, dst)) {
        ggml_tensor * lse = ggml_flash_attn_ext_get_lse_out(dst);
        GGML_ASSERT(lse->data != nullptr);
        const int64_t n = ggml_nelements(lse);
        ggml_cuda_pool_alloc<float2> meta(ctx.pool(), n);
        ggml_tensor meta_tensor = {};
        meta_tensor.data = meta.get();
        ggml_tensor pass = *dst;
        pass.src[8] = &meta_tensor;
        if (dst->src[1]->type == GGML_TYPE_Q4_0) {
            // The public Q4 geometry rejects extra operands; src[8] here is the
            // internal metadata buffer, so invoke the already-selected MMA
            // route directly instead of re-running that public gate on pass.
            ggml_cuda_flash_attn_ext_mma_f16(ctx, &pass);
        } else {
            ggml_cuda_flash_attn_ext_dispatch(ctx, &pass);
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (dst->src[1]->type == GGML_TYPE_TQNC_K && ggml_cuda_tqnc_has_failure()) return;
#endif
        if (n > 0) {
            ggml_cuda_saw_meta_to_lse<<<(n + 255)/256, 256, 0, ctx.stream()>>>(meta.get(), (float *) lse->data, n);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    ggml_cuda_flash_attn_ext_dispatch(ctx, dst);
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    const bool has_exact_tail = dst->src[5] != nullptr &&
        (dst->src[5]->type == GGML_TYPE_F32 || dst->src[5]->type == GGML_TYPE_F16 || dst->src[5]->type == GGML_TYPE_BF16) &&
        dst->src[6] != nullptr && dst->src[7] != nullptr && dst->src[8] != nullptr && dst->src[9] != nullptr;
    const bool uses_kvarn = ggml_cuda_flash_attn_ext_kvarn_uses_views(dst);
    const bool lse_requested = ggml_flash_attn_ext_get_lse_out(dst) != nullptr;
    const bool tail_bodyless = ggml_get_op_params_i32(
        dst, GGML_FLASH_ATTN_EXT_OP_PARAM_TAIL_BODYLESS) != 0;
    if (!ggml_validate_flash_attn_ext_indexed_bias(dst) ||
            (uses_kvarn && (ggml_flash_attn_ext_has_bias(dst) || (dst->src[5] && dst->src[5]->type == GGML_TYPE_I32)))) {
        return false;
    }
    const bool portable_kvarn_tail = uses_kvarn && has_exact_tail &&
        ggml_cuda_flash_attn_ext_kvarn_direct_tail_supported(device, dst);
    if (portable_kvarn_tail) {
        return ggml_cuda_flash_attn_ext_kvarn_supported(device, dst);
    }
    if (has_exact_tail) {
        const ggml_type body_k = dst->src[1]->type;
        const ggml_type body_v = dst->src[2]->type;
        const bool custom_body = body_k == GGML_TYPE_SAW_INT4 || body_v == GGML_TYPE_SAW_INT4 ||
                                 body_k == GGML_TYPE_TQNC_K || body_k == GGML_TYPE_TQNC_V ||
                                 body_v == GGML_TYPE_TQNC_K || body_v == GGML_TYPE_TQNC_V;
        if (custom_body && !ggml_cuda_custom_tail_geometry_supported(dst)) return false;
        if (!ggml_cuda_flash_attn_ext_tail_supported(
                    dst->src[1]->type, dst->src[2]->type, dst->src[5]->type, dst->src[6]->type,
                    dst->src[0]->ne[0], dst->ne[0]) ||
                !ggml_cuda_flash_attn_ext_tail_pass_supported(device, dst)) {
            return false;
        }
        // Position-split LSE (plan §3.4, F1b): the bodyless tail sub-pass runs
        // generic packed FA with no LSE path, so decline explicitly
        // (fail-closed). Indexed and merge tails export combined LSE.
        if (lse_requested && tail_bodyless) {
            return false;
        }
        return true;
    }

    if (uses_kvarn) {
        return ggml_cuda_flash_attn_ext_kvarn_supported(device, dst);
    }
    // Position-split LSE (plan §3.4, F1b): generic FA exports no LSE yet.
    // Decline explicitly (fail-closed) instead of running silently without it.
    if (lse_requested) {
        return ggml_cuda_saw_lse_supported(device, dst);
    }
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
