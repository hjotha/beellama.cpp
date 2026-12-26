#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// One batch of expert uploads in a scheduler copy callback.
class llama_moe_upload {
public:
    explicit llama_moe_upload(ggml_backend_t backend);
    ~llama_moe_upload();
    llama_moe_upload(const llama_moe_upload &) = delete;
    llama_moe_upload & operator=(const llama_moe_upload &) = delete;

    void set(ggml_tensor * tensor, const void * data, size_t offset, size_t size);

private:
    using upload_fn = void (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t, bool);
    ggml_backend_t backend;
    upload_fn upload = nullptr;
    bool pending = false;
};

// counters for the large-batch fill path of a partial group, see prepare_layer
struct llama_moe_cache_stats {
    size_t large_batches    = 0; // large batches that consulted the cache
    size_t large_hits       = 0; // selected experts that were already resident
    size_t large_fills      = 0; // selected experts admitted to the bank
    size_t large_bypass     = 0; // selected experts that did not fit and were copied directly
    size_t large_fill_bytes = 0; // host-to-device bytes for the bank fills
    size_t large_copy_bytes = 0; // host-to-device bytes for the direct scheduler copy
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share = 0.0f);
    ~llama_moe_cache();

    static bool prefill_enabled();

    // LLAMA_MOE_CACHE_PARTIAL_PREFILL=1: large batches fill and reuse the slots of a partial
    // group through the scheduler copy path, even though they cannot use its slot map
    static bool partial_prefill_enabled();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // start a graph compute: prepare_layer plans each layer at most once until the next call
    void begin_batch();

    // for a large batch whose group does not fit, fill the selected experts of w's layer that
    // fit in its quota; returns true if the layer was already prepared for this batch
    bool prepare_layer(ggml_backend_t backend, const ggml_tensor * w,
            const int32_t * ids, size_t n_ids, int64_t n_tokens);

    // account direct host-to-device bytes of the scheduler copy of a cached expert tensor
    void note_copy_upload(size_t bytes);

    llama_moe_cache_stats get_stats() const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;

// unit-test hooks for the partial planner and admission, not used by the cache itself
struct llama_moe_cache_test_batch {
    size_t used   = 0;
    size_t hits   = 0;
    size_t fills  = 0;
    size_t bypass = 0;
    std::vector<int32_t> slots; // [n_expert] after this batch
};

bool llama_moe_cache_test_admit_partial(int64_t n_tokens, int64_t n_expert, size_t n_layers,
        int64_t n_slots, bool enabled);

std::vector<llama_moe_cache_test_batch> llama_moe_cache_test_plan_partial(
        int32_t n_expert, int32_t n_slots, int32_t quota,
        const std::vector<std::vector<int32_t>> & batches);
