#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"

#include <string>
#include "llama-kv-memory-stats.h"
#include "llama-arch.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct ggml_remote_attn_kvarn_stage;
struct llama_ubatch;

enum llama_native_ram_restore_result {
    LLAMA_NATIVE_RAM_FAILED_INVALIDATED = -1,
    LLAMA_NATIVE_RAM_REJECTED_CLEAN = 0,
    LLAMA_NATIVE_RAM_RESTORED = 1,
    LLAMA_NATIVE_RAM_OK = LLAMA_NATIVE_RAM_RESTORED,
};

// Native RAM frames are target-only, KVarN4 revision-3 state. The caller must
// reserve the stated workspace separately from frame and backup storage. The
// source and digest must remain immutable until each synchronous call returns.
LLAMA_API llama_native_ram_restore_result llama_state_seq_native_ram_size(struct llama_context * ctx, llama_seq_id seq_id,
        uint32_t evaluated, uint64_t workspace_limit, size_t * size_out);
LLAMA_API llama_native_ram_restore_result llama_state_seq_native_ram_write(struct llama_context * ctx, llama_seq_id seq_id,
        uint32_t evaluated, uint8_t * dst, size_t capacity, uint8_t sha256[32], uint64_t workspace_limit);
LLAMA_API llama_native_ram_restore_result llama_state_seq_native_ram_validate(struct llama_context * ctx, llama_seq_id seq_id,
        uint32_t evaluated, const uint8_t * src, size_t size, const uint8_t sha256[32], uint64_t scratch_limit);
// Restore requires an empty destination. FAILED_INVALIDATED means that remote
// or local mutation may have begun and the caller must quarantine the slot;
// a failed shared backend also invalidates all other sessions on that backend.
LLAMA_API llama_native_ram_restore_result llama_state_seq_native_ram_restore(struct llama_context * ctx,
        llama_seq_id seq_id, uint32_t evaluated, const uint8_t * src, size_t size,
        const uint8_t sha256[32], uint64_t scratch_limit);
LLAMA_API bool llama_remote_attn_backend_failed(const struct llama_context * ctx);
// True after a failed RKVA wavefront parent cleared the context; it must be recreated.
LLAMA_API bool llama_wavefront_context_poisoned(const struct llama_context * ctx);
// One-shot, thread-local offer for the next context constructor. The caller
// retains the stage handle and must clear an unconsumed offer on failure.
LLAMA_API bool llama_remote_attn_offer_kvarn_stage(ggml_remote_attn_kvarn_stage * stage);
LLAMA_API void llama_remote_attn_clear_kvarn_stage_offer();

using llama_kvarn_ahead_capture_cb = bool (*)(void * user, ggml_backend_sched_t sched,
        ggml_cgraph * graph, const llama_ubatch * ubatch);
// Change only between decode calls; the callback must not retain graph tensors.
LLAMA_API void llama_kvarn_ahead_capture_set(llama_context * ctx, uint32_t origin,
        llama_kvarn_ahead_capture_cb callback, void * user);

// Convert a q4_0 sequence state held in RAM straight into a caller-owned
// buffer (no temporary file on the critical path). Returns the converted byte
// count and fills `out`; tokens are copied to `tokens_out`.
LLAMA_API size_t llama_state_seq_convert_data_to_mem(
        llama_context * ctx,
        const uint8_t * src, size_t size, uint64_t src_checksum,
        const llama_token * ram_tokens, size_t ram_n_tokens,
        std::vector<uint8_t> & out,
        llama_token * tokens_out, size_t capacity, size_t * count_out);

struct llama_mtp_weights_info {
    bool managed = false;
    bool resident = false;
    size_t host_bytes = 0;
    size_t allocated_bytes = 0; // backend buffer sizes, not RSS or retained file mappings
    size_t gpu_allocated_bytes = 0;
    size_t tensor_count = 0;
    uint64_t model_instance = 0;
    uint64_t model_load_count = 0;
    uint64_t main_gpu_upload_bytes = 0;
    uint64_t mtp_gpu_upload_bytes = 0; // cumulative, including uploads to failed/retired allocations
    uint64_t mtp_reloads = 0;
    uint64_t backing_hash = 0;
};

enum class llama_mtp_weights_fault : uint8_t { none, allocation, upload };

// Exclusive model owner only, with all contexts/speculation destroyed and no adapters.
// Validation failure leaves residency unchanged. Failed reupload clears optional bindings;
// the main model and host backing survive.
// fault is for deterministic failure-injection checks; production callers use none.
LLAMA_API bool llama_model_mtp_weights_set_resident(
        llama_model * model, bool resident, llama_mtp_weights_fault fault = llama_mtp_weights_fault::none);
// Do not read concurrently with residency changes; publish a copy for HTTP status.
extern "C" LLAMA_API llama_mtp_weights_info llama_model_mtp_weights_get_info(const llama_model * model);

// Per-layer, per-field diagnostic of the LIVE KVarN state of one sequence.
// One line per layer: placement (local/remote), live cells, live position range,
// payload type/bit widths and a hash over that layer's LIVE payload (padding and
// inactive cells excluded). Returns an empty string when the context memory is
// not a KVarN cache. This exists because diffing a serialized blob cannot say
// which layer or field diverged, and a large byte delta alone is not evidence of
// a defect.
LLAMA_API std::string llama_kvarn_live_layer_table(struct llama_context * ctx, llama_seq_id seq_id);

// PROOF HELPER for the live-span mapping: rewrite exactly one byte inside the
// live span of a given tensor row (or inside an INACTIVE row when `live` is
// false) and report whether that byte was actually written. Used by the test to
// prove the live hash can detect a one-live-byte mutation and that an inactive
// byte is outside the live span.
LLAMA_API bool llama_kvarn_probe_mutation(struct llama_context * ctx, llama_seq_id seq_id,
        int layer_index, const char * tensor, uint32_t row, bool live);

// INDEPENDENT proof of the live-span mapping. Rewrites ONE byte of ONE
// (head, group|slot) span selected by the AUTHORITATIVE view layout (nb[1] head
// stride, nb[2] group/slot stride, group = cell / KVAR_N_GROUP), and reports the
// span it touched plus the materialized full-logit vector AFTER the rewrite. The
// verifier therefore does not reuse the hashing formula: it checks that a live
// mutation changes the materialized output, and that a byte outside the live span
// does not.
LLAMA_API bool llama_kvarn_probe_head_span(struct llama_context * ctx, llama_seq_id seq_id,
        int layer_index, uint32_t head, uint32_t group_or_slot, const char * tensor,
        bool live, uint8_t * orig_out, uint8_t * new_out, uint32_t * group_used_out);
// F4: returns the exact leaf bytes/values the attention consumer actually read
// for (layer, head, position) on its most recent routing, together with the
// source identity (route/range/name/type/offset). `float` output holds the
// dequantized values for F16/F32 leaves and the raw bytes (as floats) for
// quantized/permuted leaves; `info` always states which one it is.
LLAMA_API bool llama_kvarn_captured_head(struct llama_context * ctx, int layer, bool value,
        uint32_t head, llama_pos pos, size_t index, float * out, size_t n_out, char * info, size_t info_len);
LLAMA_API size_t llama_kvarn_capture_routes(struct llama_context * ctx, int layer, bool value, uint32_t head);
LLAMA_API void llama_kvarn_capture_clear(struct llama_context * ctx);

LLAMA_API bool llama_kvarn_materialized_probe(struct llama_context * ctx, llama_seq_id seq_id,
        int layer_index, uint32_t head, bool value, llama_pos pos, std::vector<float> * out);
LLAMA_API bool llama_kvarn_probe_restore_byte(struct llama_context * ctx, llama_seq_id seq_id,
        int layer_index, uint32_t head, uint32_t group, const char * tensor, uint8_t orig);
// Remote-overflow probe: mutate one byte of the occupied Q4 companion storage
// (live, first owned cell with pos >= P) or of an empty cell (inactive).
LLAMA_API bool llama_kvarn_probe_remote_span(struct llama_context * ctx, llama_seq_id seq_id,
        int layer_index, uint32_t head, bool value, bool live,
        uint8_t * orig_out, uint8_t * new_out, uint32_t * row_used_out,
        llama_pos * pos_used_out);
LLAMA_API bool llama_kvarn_probe_remote_restore(struct llama_context * ctx, llama_seq_id seq_id,
        int layer_index, uint32_t head, bool value, uint32_t row, uint8_t orig);

// [TAG_SLOT_SAVE_CHECKPOINTS] Lineage epoch of the mixed KVarN state. Partial snapshots
// (context checkpoints) replay only into the exact owner epoch they were captured under; a
// full-state restore advances the epoch, which strands checkpoints persisted next to a state
// file. The durable companion stores the epoch at save time and the server adopts it after the
// restore. Returns 0 when the context memory is not a mixed KVarN cache.
LLAMA_API uint64_t llama_kvarn_state_owner_epoch(struct llama_context * ctx);

// Adopt `epoch` as the current mixed KVarN owner epoch (see above). Returns true when the
// epoch is now in effect; 0 and UINT64_MAX are refused.
LLAMA_API bool llama_kvarn_adopt_state_owner_epoch(struct llama_context * ctx, uint64_t epoch);

// [TAG_SLOT_SAVE_CHECKPOINTS] Process-random owner id of the mixed KVarN state. Partial
// snapshots are owner-bound: the full-state restore recreates the cells but not this id, so
// a durable checkpoint companion stores it and the server adopts it after the restore
// (fine-grained cell-reference checks still validate every replay). Returns 0 when the
// context memory is not a mixed KVarN cache.
LLAMA_API uint64_t llama_kvarn_state_owner_id(struct llama_context * ctx);

// Adopt `owner_id` as the current mixed KVarN owner id (see above). Returns true when the
// id is now in effect; 0 is refused.
LLAMA_API bool llama_kvarn_adopt_state_owner_id(struct llama_context * ctx, uint64_t owner_id);

LLAMA_API uint64_t llama_kvarn_state_owner_epoch_seq(struct llama_context * ctx, llama_seq_id seq_id);
LLAMA_API bool llama_kvarn_adopt_state_owner_epoch_seq(struct llama_context * ctx, llama_seq_id seq_id, uint64_t epoch);
LLAMA_API uint64_t llama_kvarn_state_owner_id_seq(struct llama_context * ctx, llama_seq_id seq_id);
LLAMA_API bool llama_kvarn_adopt_state_owner_id_seq(struct llama_context * ctx, llama_seq_id seq_id, uint64_t owner_id);

// Managed MTP target, owner-thread only. Zero means no tracked unmasked NextN decode.
// State imports, failed/new decodes, encode, output reservation and a NextN mode change invalidate the ID.
// IDs are monotonic within a context; a context and its ID must be kept together.
LLAMA_API uint64_t llama_get_nextn_decode_id(const llama_context * ctx);
LLAMA_API bool llama_matches_nextn_decode(const llama_context * ctx, uint64_t id, const llama_batch & batch);

struct llama_prompt_cache_profile {
    uint64_t context_instance;
    int32_t rotation_k;
    int32_t rotation_v;
    llama_context_type ctx_type;
    llama_rope_scaling_type rope_scaling_type;
    float rope_freq_base;
    float rope_freq_scale;
    uint32_t n_ctx_orig_yarn;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    bool causal_attn;
    bool kv_unified;
    bool kv_paged;
    bool flash_attn;
    int32_t nextn_layer_offset;
    ggml_type type_k;
    ggml_type type_v;
    ggml_type type_k_aux;
    ggml_type type_v_aux;
    bool kv_layout_known;
    llama_pos attn_min;
    llama_pos attn_max;
    llama_pos attn_aux_min;
    llama_pos attn_aux_max;
    // Components omitted by PARTIAL_ONLY, in stable implementation order.
    // Four pairs cover the current maximum (DSV4); overflow/unknown refuses reuse.
    bool partial_retained_known;
    uint32_t partial_retained_count;
    std::array<llama_pos, 8> partial_retained_bounds;
};

// Context owner thread only. Allocation size and recurrent rollback capacity do not change KV semantics.
LLAMA_API llama_prompt_cache_profile llama_get_prompt_cache_profile(const llama_context * ctx, llama_seq_id seq_id = -1);

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);
// Device of the resident output weight, including explicit tensor overrides.
LLAMA_API ggml_backend_dev_t llama_model_get_output_device(const struct llama_model * model);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);
LLAMA_API llama_kv_memory_stats llama_get_kv_memory_stats(const struct llama_context * ctx);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
//
// extern "C" so an out-of-tree C caller links against these. The rest of this
// header is C++ on purpose -- several entry points return std::map / std::vector --
// so it cannot be wrapped at file scope. See patches/0004.
extern "C" LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
extern "C" LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

extern "C" LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);
// returns true if the draft model carries a DSpark Markov head. Both lineages declare
// general.architecture = dflash, so this is how to tell them apart.
LLAMA_API bool            llama_model_has_dspark_markov_head(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

//
// multi-layer hidden-state tap (EAGLE3 / dspark target-feature reuse)
//
// Register an ordered set of intermediate decoder layers to capture. After a
// decode, the per-layer outputs are concatenated per position into a row of
// width [n_capture_layers * n_embd], laid out [layer0 | layer1 | ...] in the
// same order as layer_ids. Pass n_layers == 0 to disable.
//
// This is the shared primitive both EAGLE3-proper and dspark consume: where the
// pre-norm path above exposes one final-layer hidden vector, this exposes an
// arbitrary set of intermediate layers in one concatenated row.
LLAMA_API void llama_set_capture_layers(struct llama_context * ctx, const int32_t * layer_ids, size_t n_layers);

LLAMA_API uint32_t llama_get_n_capture(struct llama_context * ctx);

// mirrors llama_get_embeddings_pre_norm / _ith
LLAMA_API float * llama_get_embeddings_capture(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_capture_ith(struct llama_context * ctx, int32_t i);

// Arm the next plain, single-sequence DFlash2 prompt batch for device capture.
LLAMA_API bool llama_prepare_dflash2_prefill_capture(
        struct llama_context * target, const struct llama_context * draft,
        const int32_t * layers, size_t n_layers, uint32_t rows);
// Drain draft reads before permitting target graph reuse or reset.
LLAMA_API void llama_finish_dflash2_prefill_capture(struct llama_context * target);
LLAMA_API bool llama_decode_dflash2_prefill_capture(
        struct llama_context * draft, struct llama_context * target, struct llama_batch batch, uint32_t first_row, int32_t * ret);

//
// dspark drafter: target-tap context window staging
//
// The dspark speculative-decoding drafter (EAGLE-style, block-diffusion) attends
// to a small, growing window of the TARGET model's captured multi-layer tap
// features (see llama_set_capture_layers above) as well as its own draft-block
// tokens. The context window doesn't fit llama_batch.token/embd: it has a
// different width (n_embd_cap = n_capture_layers * n_embd, i.e. RAW pre-fc tap
// concatenation) and a different row count than the draft block, so it is
// staged out of band, consumed by the drafter's graph on its next decode() call.
//
// feat is [n_ctx_rows * n_embd_cap] row-major (row i = position pos[i]'s
// concatenated tap feature). pos may be null, in which case rows are assumed
// to be contiguous positions starting at 0 (only useful for one-shot testing;
// real multi-round callers should always pass explicit positions). Pass
// n_ctx_rows <= 0 or feat == nullptr to clear the staged context.
LLAMA_API void llama_set_dspark_ctx(struct llama_context * ctx,
                                    const float *          feat,
                                    int64_t                n_ctx_rows,
                                    int64_t                n_embd_cap,
                                    const int32_t *        pos);

//
// dspark drafter: model-level metadata + auxiliary-head weights
//
// The Phase 2 block-draft loop (common/speculative.cpp) needs a handful of
// dspark hparams that aren't reachable through the public llama.h surface:
//   - n_capture (target_layer_ids count): dspark ships no tokenizer of its own
//     (converter calls _set_vocab_none()), so the real vocab width and the
//     target-tap layer count both live outside the normal vocab/hparams path
//     that other archs expose generically. See src/models/dspark.cpp's
//     load_arch_tensors for the mirror-image loader-side fix.
//   - the Markov head's raw weights: the resample that applies them
//     (base_logits[step] + markov_w2(markov_w1(prev_token))) runs host-side,
//     strictly sequentially -- one step at a time, chaining the ACTUALLY
//     sampled token into the next step's lookup, never batched across the
//     block. At low rank this is cheap enough
//     as a plain host embedding-lookup + dot-product loop, so it doesn't need
//     a graph -- it just needs the weights as host floats.
struct llama_dspark_meta {
    int64_t n_embd          = 0;
    int64_t n_vocab         = 0;  // from token_embd.weight's own shape, not the (empty) vocab
    int64_t n_capture       = 0;  // target_layer_ids count
    int64_t n_embd_cap      = 0;  // n_capture * n_embd (raw pre-fc tap width)
    int32_t block_size      = 0;
    int32_t mask_token_id   = 0;
    int64_t markov_rank     = 0;      // 0 if the checkpoint has no markov head
    bool    graph_corrected = false;  // greedy predecessor chain already applied on device
};

// Returns false if `model` is not a loaded dspark model (block_size == 0).
LLAMA_API bool llama_model_dspark_get_meta(const struct llama_model * model, llama_dspark_meta * out);

// Only the "vanilla" markov head (a plain low-rank embedding + linear pair,
// VanillaMarkov in the DeepSpec reference) is supported here: it's the only
// variant present in shipped GGUFs today -- gated/rnn markov heads carry
// extra gate_proj/joint_proj tensors that dspark's GGUF converter and
// load_arch_tensors() don't currently map (see src/models/dspark.cpp).
//
// w1 and w2 are both returned as [n_vocab * n_rank] row-major (rank
// fastest-varying), matching their GGUF storage (ne = [n_rank, n_vocab]):
//   w1[token_id * n_rank + r] == markov_w1.weight[token_id][r]  (embedding row)
//   w2[token_id * n_rank + r] == markov_w2.weight[token_id][r]  (mul_mat weight row)
// Returns false (leaving w1/w2 untouched) if the model has no markov head.
LLAMA_API bool llama_model_dspark_get_markov(const struct llama_model * model,
                                             std::vector<float> &       w1,
                                             std::vector<float> &       w2);

// Explicit source Hadamard widths (0 = unrotated). The q4 wire format does
// not encode these; callers must preserve them with the snapshot metadata.
LLAMA_API size_t llama_state_seq_convert_data_rotated(
    llama_context * ctx, const uint8_t * src, size_t size, uint64_t checksum,
    const llama_token * tokens, size_t n_tokens, const char * dst,
    llama_token * out, size_t capacity, size_t * count, int32_t rotation_k, int32_t rotation_v);
LLAMA_API size_t llama_state_seq_convert_file_rotated(
    llama_context * ctx, const char * src, size_t offset, size_t size, uint64_t checksum,
    const char * dst, llama_token * out, size_t capacity, size_t * count,
    int32_t rotation_k, int32_t rotation_v);

// ---------------------------------------------------------------------------
// F4 import forensics: section map of a sequence-state blob.
//
// Walks the REAL serialized bytes of the mixed frame carried by a sequence
// snapshot and renders every contiguous region with the schema
//   {start, end, kind, layer, field, stream, count, stride, checksum}
// using ABSOLUTE offsets in the sequence blob (the 8-byte sequence header and
// the 16-byte mixed envelope are included). Returns an empty string when the
// blob carries no mixed frame, and never invents a layout: a frame the real
// parser would reject makes this throw-free call report the failure text.
LLAMA_API std::string llama_mixed_state_section_map(const uint8_t * seq_blob, size_t size);

// Locates `offset` (absolute, sequence-blob coordinates) inside that map and
// writes the owning region to *out_text. Returns false when the blob has no
// mixed frame or the offset is not covered by it.
LLAMA_API bool llama_mixed_state_locate(const uint8_t * seq_blob, size_t size,
        size_t offset, std::string * out_text);

// Writer-side section map of the most recent state save performed with
// F4_STATE_SECTIONS in the environment; empty otherwise. Recorded while the
// bytes are emitted, independent of the reader walk above.
LLAMA_API std::string llama_mixed_state_write_section_map(void);

// Per-section byte comparison of two sequence-state blobs that share the same
// mixed-frame schema. For every section pair: kind/layer/stream/size, whether
// the region is byte-identical, how many bytes differ, and the first differing
// offset RELATIVE TO THAT SECTION (so a payload divergence is reported inside
// the payload it belongs to, not as an opaque absolute offset). Sections whose
// kind/layer/stream/size disagree are reported as STRUCTURE MISMATCH, which is
// a layout difference between representations and not by itself a defect.
LLAMA_API std::string llama_mixed_state_section_diff(
        const uint8_t * a, size_t na, const uint8_t * b, size_t nb);

// Start/end (absolute, sequence-blob coordinates) of whatever the hybrid
// memory appends AFTER the mixed attention frame - for this model the
// DeltaNet recurrent state, written by llama_memory_recurrent::state_write.
// Both a split and a pure sequence put the recurrent region LAST and serialize
// it with the same writer, so equal-length tails of two blobs are one
// representation and a byte comparison of them IS normalized. Returns false
// when the blob carries no mixed frame.
LLAMA_API bool llama_mixed_state_post_frame(const uint8_t * seq_blob, size_t size,
        size_t * out_start, size_t * out_end);

// Per-model-layer view of the LIVE DeltaNet recurrent state (r_l / s_l / p_l)
// read straight from the tensors the model consumes, plus a byte disagreement
// scan between two contexts at the same freeze point. This is the recurrent
// counterpart of llama_mixed_state_section_diff: the attention frame has a
// schema to walk, the recurrent tail does not, so the only honest normalized
// comparison is between the tensors themselves (same writer, same layout, two
// contexts). Reports the first differing byte per layer/tensor.
LLAMA_API std::string llama_recurrent_state_diff(llama_context * ctx_a, llama_context * ctx_b,
        llama_seq_id seq_id);

// F4 fixture-only: tag the dump stream produced while a given context is
// evaluating its graph. The test sets a tag immediately BEFORE each prefill so
// every dumped node carries the configuration that produced it; changing the
// tag resets the evaluation counter, which is what prevents a sample captured
// during one prefill from ever being attributed to another.
LLAMA_API void llama_f4_set_dump_tag(const char * tag);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);
