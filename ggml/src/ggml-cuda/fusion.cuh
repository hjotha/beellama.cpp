#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer);

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          int                 node_idx,
                                          int                 node_count,
                                          const int *         out_nodes,
                                          int                 out_count,
                                          bool                is_topk_moe = false);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_cuda_try_fwht_ptq1_ada_q8(ggml_backend_cuda_context & ctx,
                                    ggml_cgraph *               graph,
                                    int                         index,
                                    const ggml_tensor *         x,
                                    const ggml_tensor *         signs);
#endif

void ggml_cuda_trace_counter(const char * phase, const ggml_cgraph * graph,
                             uint64_t value = 1, uint32_t flags = 0);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, bool has_shifted_reference_plan = false);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
