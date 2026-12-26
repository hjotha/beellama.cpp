#pragma once

#include "server-common.h"
#include "server-task.h"

#include <algorithm>
#include <array>
#include <list>
#include <memory>
#include <vector>

// Some memory layouts need a durable checkpoint even when ordinary attention
// retains the complete prefix (pos_min == 0). In that case the live suffix
// threshold alone would not enter checkpoint selection.
static inline bool server_prompt_reuse_requires_checkpoint_search(
        bool      state_required,
        llama_pos pos_min,
        llama_pos pos_min_threshold) {
    return state_required || pos_min >= pos_min_threshold;
}

static inline void server_prompt_cache_commit_source(std::string & source, size_t reused_tokens) {
    if (!reused_tokens) source = "none";
}

static inline bool server_prompt_checkpoint_must_prune(
        bool mtp, llama_pos pos_max, int64_t n_tokens,
        llama_pos pos_next, int64_t n_prefix, int64_t n_past) {
    // MTP's pending hidden row must stay within the restored continuation,
    // even when later tokens still match the incoming request.
    return pos_max > pos_next || n_tokens > n_prefix || (mtp && n_tokens > n_past);
}

// Durable KVarN checkpoints follow the physical descriptor boundary. Ordinary
// standard and recurrent caches do not impose a Bee-specific prompt cadence.
static inline int32_t server_prompt_reuse_alignment(int32_t kvarn_group) {
    return kvarn_group > 0 ? kvarn_group : 1;
}

// A reduced physical ubatch preserves its seam even with a larger parent batch.
// Otherwise checkpoint cuts use the logical batch; alignment1 stays unchanged.
struct server_prompt_checkpoint_cadence {
    int ubatch;
    int batch_cap;
    std::array<int, 3> offsets;

    server_prompt_checkpoint_cadence(int batch, int requested_ubatch, int physical_ubatch, int alignment)
        : ubatch(alignment > 1 ? physical_ubatch : requested_ubatch),
          batch_cap(alignment > 1 && physical_ubatch < requested_ubatch ?
                  std::min(batch, physical_ubatch) : batch),
          offsets{4 + ubatch, 4, 1} {
        GGML_ASSERT(batch > 0 && requested_ubatch > 0 && physical_ubatch > 0 &&
                    physical_ubatch <= requested_ubatch && alignment > 0);
    }

    int n_last(int offset) const { return std::min(batch_cap, offset); }
    bool near_end(int64_t total, int64_t processed) const { return total < processed + ubatch; }
};

static inline int64_t server_prompt_checkpoint_boundary(
        int64_t n_prompt_tokens,
        int64_t n_tokens_remaining,
        int32_t alignment) {
    GGML_ASSERT(alignment > 0);
    const int64_t boundary = n_prompt_tokens - n_tokens_remaining;
    return boundary > 0 ? boundary - boundary % alignment : 0;
}

// Keep durable checkpoints distributed across the context even when callers do
// not provide chat message spans. This bounds historical reprocessing instead
// of concentrating every checkpoint near the latest prompt tail.
static inline int64_t server_prompt_checkpoint_interval(
        int64_t n_ctx,
        int32_t n_checkpoints,
        int32_t min_step,
        int32_t alignment) {
    GGML_ASSERT(alignment > 0);
    if (n_ctx <= 0 || n_checkpoints <= 0) {
        return 0;
    }
    const int64_t budget_step = (n_ctx + n_checkpoints - 1) / n_checkpoints;
    const int64_t requested = std::max<int64_t>(std::max(0, min_step), budget_step);
    return ((requested + alignment - 1) / alignment) * alignment;
}

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min,
            int32_t reuse_alignment = 1, bool force_checkpoint = false, bool limit_checkpoint_tokens = false) const;
};

enum server_prompt_state_kind {
    SERVER_PROMPT_STATE_MAIN,
    SERVER_PROMPT_STATE_DRAFT,
    SERVER_PROMPT_STATE_SPECULATIVE,
};

enum server_prompt_reuse_reason {
    SERVER_PROMPT_REUSE_NONE,
    SERVER_PROMPT_REUSE_NATIVE,
    SERVER_PROMPT_REUSE_CHECKPOINT,
    SERVER_PROMPT_REUSE_SELF_CONTAINED,
};

struct server_prompt_reuse_plan {
    size_t lexical_tokens = 0;
    size_t restorable_tokens = 0;
    server_prompt_reuse_reason reason = SERVER_PROMPT_REUSE_NONE;
};

static inline server_prompt_reuse_plan server_prompt_plan_reuse(
        const server_prompt & prompt,
        const server_tokens & requested,
        int32_t reuse_alignment,
        size_t native_restorable_tokens,
        bool self_contained) {
    const int32_t alignment = std::max(1, reuse_alignment);
    server_prompt_reuse_plan result;
    result.lexical_tokens = prompt.tokens.get_common_prefix(requested);
    result.restorable_tokens = std::min(result.lexical_tokens, native_restorable_tokens);
    if (result.restorable_tokens > 0) {
        result.reason = SERVER_PROMPT_REUSE_NATIVE;
    }

    if (self_contained && result.lexical_tokens == prompt.tokens.size()) {
        result.restorable_tokens = result.lexical_tokens;
        result.reason = SERVER_PROMPT_REUSE_SELF_CONTAINED;
        return result;
    }

    const llama_pos requested_p0 = requested.pos_next(result.lexical_tokens);
    for (const auto & checkpoint : prompt.checkpoints) {
        if (checkpoint->n_tokens > 0 &&
                checkpoint->n_tokens <= int64_t(result.lexical_tokens) &&
                checkpoint->n_tokens%alignment == 0 &&
                checkpoint->pos_max <= requested_p0 &&
                size_t(checkpoint->n_tokens) > result.restorable_tokens) {
            result.restorable_tokens = size_t(checkpoint->n_tokens);
            result.reason = SERVER_PROMPT_REUSE_CHECKPOINT;
        }
    }
    return result;
}

static inline bool server_prompt_candidate_rollback_safe(
        const server_prompt & prompt, const server_tokens & requested,
        int32_t reuse_alignment, uint32_t native_rollback_limit) {
    const auto plan = server_prompt_plan_reuse(prompt, requested, reuse_alignment, 0, true);
    if (plan.restorable_tokens != 0 || native_rollback_limit == UINT32_MAX) {
        return true;
    }
    const int64_t rollback = int64_t(prompt.tokens.pos_next()) - int64_t(prompt.tokens.pos_next(plan.lexical_tokens));
    return rollback <= int64_t(native_rollback_limit);
}

// [TAG_SLOT_SAVE_ALIGNED] A slot save substitutes a prompt checkpoint for the live state
// when the live state does not already end on a descriptor boundary. A hybrid/recurrent
// memory cannot trim a suffix on restore, so an unaligned snapshot is reusable only by a
// request that repeats it in full - anything shorter falls back to a cold re-prefill. The
// newest aligned checkpoint is the closest boundary the memory can actually be rolled back
// to, so it is the state worth persisting; the dropped tail is re-prefilled on the next
// matching request.
static inline std::shared_ptr<const common_prompt_checkpoint> server_prompt_save_aligned_checkpoint(
        const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints,
        int64_t n_tokens_live,
        int32_t reuse_alignment) {
    const int32_t alignment = std::max(1, reuse_alignment);
    const int64_t boundary = n_tokens_live - n_tokens_live%alignment;
    if (boundary <= 0 || boundary >= n_tokens_live) {
        return nullptr; // already aligned (or nothing to keep): save the live state as-is
    }
    for (auto it = checkpoints.rbegin(); it != checkpoints.rend(); ++it) {
        const auto & checkpoint = *it;
        if (checkpoint && checkpoint->n_tokens > 0 && checkpoint->n_tokens <= boundary &&
                !checkpoint->data_tgt.empty()) {
            return checkpoint;
        }
    }
    return nullptr;
}

inline bool server_draft_context_owns_state(bool has_draft_context, bool draft_memory_is_shared) {
    return has_draft_context && !draft_memory_is_shared;
}

struct server_prompt_cache_state_io {
    bool has_draft;
    bool has_speculative;
    std::function<bool(
            const uint8_t *, size_t,
            const uint8_t *, size_t,
            const uint8_t *, size_t)> restore_transaction;
};

struct server_prompt_state_view {
    const uint8_t * data = nullptr;
    size_t size = 0;
};

struct server_prompt_restore_transaction_io {
    bool restore_target;
    bool restore_draft;
    bool restore_speculative;
    std::function<bool(server_prompt_state_kind, server_prompt_state_view)> prepare;
    std::function<void(server_prompt_state_kind)> commit;
};

enum server_prompt_restore_reason {
    SERVER_PROMPT_RESTORE_NONE,
    SERVER_PROMPT_RESTORE_INVALID_IO,
    SERVER_PROMPT_RESTORE_MISSING_REQUIRED_STATE,
    SERVER_PROMPT_RESTORE_PREPARE_REJECTED,
};

struct server_prompt_restore_result {
    bool success = false;
    bool has_component = false;
    server_prompt_state_kind component = SERVER_PROMPT_STATE_MAIN;
    server_prompt_restore_reason reason = SERVER_PROMPT_RESTORE_NONE;
};

struct server_prompt_restore_timings {
    int64_t prepare_us = 0;
    int64_t commit_us = 0;
};

server_prompt_restore_result server_prompt_restore_transaction_diagnostic(
        server_prompt_state_view target,
        server_prompt_state_view draft,
        server_prompt_state_view speculative,
        const server_prompt_restore_transaction_io & io,
        server_prompt_restore_timings * timings = nullptr);

bool server_prompt_restore_transaction(
        server_prompt_state_view target,
        server_prompt_state_view draft,
        server_prompt_state_view speculative,
        const server_prompt_restore_transaction_io & io);

bool server_prompt_restore_transaction(
        llama_context * target,
        llama_context * draft,
        common_speculative * speculative,
        llama_seq_id seq_id,
        llama_state_seq_flags flags,
        server_prompt_state_view target_state,
        server_prompt_state_view draft_state,
        server_prompt_state_view speculative_state,
        bool restore_target,
        bool restore_draft,
        bool restore_speculative);

server_prompt_restore_result server_prompt_restore_transaction_diagnostic(
        llama_context * target,
        llama_context * draft,
        common_speculative * speculative,
        llama_seq_id seq_id,
        llama_state_seq_flags flags,
        server_prompt_state_view target_state,
        server_prompt_state_view draft_state,
        server_prompt_state_view speculative_state,
        bool restore_target,
        bool restore_draft,
        bool restore_speculative,
        server_prompt_restore_timings * timings = nullptr);

struct server_prompt_data {
    std::vector<uint8_t> main;
    std::vector<uint8_t> drft;
    std::vector<uint8_t> spec;

    size_t size() const {
        return main.capacity() + drft.capacity() + spec.capacity();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;
    const llama_model * model = nullptr;
    uint64_t model_instance = 0;
    std::string layout_tgt;
    std::string layout_dft;
    llama_pos pos_tgt = -1;
    llama_pos pos_dft = -1;
    uint64_t checksum = 0;
    bool native_ram = false;
    std::array<uint8_t, 32> native_sha256{};
    bool quarantined = false;

    bool has_draft() const { return !data.drft.empty(); }
    uint64_t digest() const;

    size_t private_size() const {
        return sizeof(*this) + 2*sizeof(void *) + data.size() + prompt.tokens.cache_size() +
            layout_tgt.capacity() + layout_dft.capacity() + prompt.checkpoints.size()*
            (sizeof(std::shared_ptr<const common_prompt_checkpoint>) + 2*sizeof(void *));
    }

    size_t size() const {
        size_t res = private_size();
        for (const auto & ckpt : prompt.checkpoints) { res += ckpt->size() + 2*sizeof(void *); }
        return res;
    }

    // Payload-only accounting: serialized target/draft/speculative bytes and
    // shared checkpoint buffers. Container/token capacity and allocator
    // overhead are intentionally excluded.
    size_t accounted_size() const {
        size_t res = data.size();
        for (const auto & ckpt : prompt.checkpoints) { res += ckpt->size() + 2*sizeof(void *); }
        return res;
    }

};

enum class server_prompt_cache_result { unchanged, hit, miss, needs_bootstrap };

struct common_speculative;

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    uint64_t admission_attempts = 0;
    uint64_t admission_successes = 0;
    uint64_t admission_failures = 0;
    uint64_t restore_attempts = 0;
    uint64_t restore_successes = 0;
    uint64_t restore_failures = 0;

    // Payload-only accounting: serialized target/draft/speculative bytes and
    // deduplicated shared checkpoint buffers. Container/token capacity and
    // allocator overhead are intentionally excluded.
    size_t accounted_size() const;

    size_t size(const server_prompt_cache_state * extra = nullptr) const;

    size_t n_tokens() const;

    std::string last_reason;
    bool native_context_invalidated = false;

    bool save(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft,
            common_speculative * spec, llama_seq_id id_slot);

    bool has_better(
            const server_prompt & prompt,
            const server_tokens & tokens_new,
            size_t live_native_restorable_tokens,
            int32_t reuse_alignment,
            uint32_t native_rollback_limit,
            const std::vector<common_adapter_lora_info> & lora_new) const;

    server_prompt_cache_result load(server_prompt & prompt, const server_tokens & tokens_new,
            llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, llama_seq_id id_slot,
            const server_prompt_cache_state * excluded = nullptr,
            server_prompt_restore_timings * timings = nullptr,
            int32_t reuse_alignment = 1, uint32_t native_rollback_limit = UINT32_MAX,
            const std::vector<common_adapter_lora_info> * lora_new = nullptr);

    server_prompt_cache_result restore(server_prompt & prompt, const server_prompt_cache_state & state,
            llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, llama_seq_id id_slot);

    bool make_room(size_t bytes, const server_prompt_cache_state * incoming = nullptr,
            const server_prompt_cache_state * keep = nullptr);
    bool reserve_transient(size_t bytes);
    // Reserve only currently free cache budget. Unlike reserve_transient(),
    // this never evicts a reusable state, including when admission fails.
    bool reserve_transient_without_eviction(size_t bytes);
    void release_transient(size_t bytes);
    size_t evictions = 0;

    void update();

private:
    size_t transient_bytes = 0;
    bool restore_invalid = false;
    bool save_native(const server_prompt &, llama_context *, llama_seq_id, size_t, llama_pos);
    server_prompt_cache_result restore_native(server_prompt &, const server_prompt_cache_state &,
                                              llama_context *, llama_seq_id, bool);
    server_prompt_cache_result restore_impl(server_prompt & prompt, const server_prompt_cache_state & state,
            llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, llama_seq_id id_slot,
            bool copy_prompt, bool allow_bootstrap, server_prompt_restore_timings * timings = nullptr);
};

// Query each owned memory's non-mutating suffix-removal plan, using the common safe boundary.
size_t server_prompt_live_native_restorable(const server_prompt & prompt, const server_tokens & requested,
        llama_context * target, llama_context * draft, llama_seq_id id);

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    // Actual cache contexts: selection must rank a restorable boundary, not only lexical LCP.
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr; // owned draft only; never a shared MTP cache
    int32_t reuse_alignment = 1;
    bool has_cached_prompts = false;
    bool prompt_cleanup_failed = false;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task,
            const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache,
            uint32_t native_rollback_limit) const;
};
