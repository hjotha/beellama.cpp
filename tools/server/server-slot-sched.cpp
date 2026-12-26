#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include "server-native-ram-transaction.h"
#include "../../src/llama-state-rollback.h"
#include "src/llama-ext.h"
#include "src/llama-context.h"
#define XXH_STATIC_LINKING_ONLY
#include "hash/xxhash/xxhash.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>

#if defined(__linux__)
#    include <sys/vfs.h>
#    include <sys/statfs.h>
#endif
#include <unordered_set>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min,
        int32_t reuse_alignment, bool force_checkpoint, bool limit_checkpoint_tokens) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (!force_checkpoint && pos_min < pos_min_thold) {
        return res;
    }

    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            if (cur.pos_max > res.pos_next ||
                    (limit_checkpoint_tokens && cur.n_tokens > n_prefix) ||
                    cur.n_tokens < 0 || cur.n_tokens % std::max(1, reuse_alignment) != 0) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

size_t server_prompt_cache::accounted_size() const {
    size_t res = 0;
    std::unordered_set<const void *> checkpoint_storage;

    for (const auto & state : states) {
        res += state.data.size();
        for (const auto & checkpoint : state.prompt.checkpoints) {
            if (!checkpoint->data_tgt.empty() &&
                    checkpoint_storage.insert(checkpoint->data_tgt.data()).second) {
                res += checkpoint->data_tgt.size();
            }
            if (!checkpoint->data_dft.empty() &&
                    checkpoint_storage.insert(checkpoint->data_dft.data()).second) {
                res += checkpoint->data_dft.size();
            }
            res += checkpoint->data_spec.size();
        }
    }
    return res;
}

//
// server_prompt_cache
//
size_t server_prompt_cache::size(const server_prompt_cache_state * extra) const {
    size_t res = transient_bytes;
    bool found_extra = false;
    std::unordered_set<const common_prompt_checkpoint *> checkpoints;
    auto add = [&](const server_prompt_cache_state & state) {
        res += state.private_size();
        for (const auto & c : state.prompt.checkpoints) {
            if (checkpoints.insert(c.get()).second) { res += c->size() + 2*sizeof(void *); }
        }
    };
    for (const auto & state : states) {
        add(state);
        found_extra = found_extra || &state == extra;
    }
    if (extra && !found_extra) { add(*extra); }
    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

uint64_t server_prompt_cache_state::digest() const {
    XXH64_state_t hash;
    XXH64_reset(&hash, 0);
    auto add = [&](const void * ptr, size_t n) { XXH64_update(&hash, ptr, n); };
    auto bytes = [&](const std::vector<uint8_t> & v) {
        const size_t n = v.size();
        add(&n, sizeof(n));
        add(v.data(), n);
    };
    add(&model_instance, sizeof(model_instance));
    add(&native_ram, sizeof(native_ram));
    add(native_sha256.data(), native_sha256.size());
    add(layout_tgt.data(), layout_tgt.size());
    add(layout_dft.data(), layout_dft.size());
    add(&pos_tgt, sizeof(pos_tgt));
    add(&pos_dft, sizeof(pos_dft));
    const uint64_t tokens_hash = prompt.tokens.cache_digest();
    add(&tokens_hash, sizeof(tokens_hash));
    bytes(data.main); bytes(data.drft); bytes(data.spec);
    for (const auto & c : prompt.checkpoints) {
        add(&c->instance_tgt, sizeof(c->instance_tgt)); add(&c->instance_dft, sizeof(c->instance_dft));
        add(c->layout_tgt.data(), c->layout_tgt.size()); add(c->layout_dft.data(), c->layout_dft.size());
        add(c->attention_tgt.data(), sizeof(c->attention_tgt)); add(c->attention_dft.data(), sizeof(c->attention_dft));
        add(c->retained_tgt.data(), sizeof(c->retained_tgt)); add(c->retained_dft.data(), sizeof(c->retained_dft));
        add(&c->retained_count_tgt, sizeof(c->retained_count_tgt)); add(&c->retained_count_dft, sizeof(c->retained_count_dft));
        add(&c->draft_base_valid, sizeof(c->draft_base_valid)); add(&c->id_task, sizeof(c->id_task));
        add(&c->n_tokens, sizeof(c->n_tokens));
        add(&c->pos_min, sizeof(c->pos_min)); add(&c->pos_max, sizeof(c->pos_max));
        add(&c->flags_tgt, sizeof(c->flags_tgt)); add(&c->flags_dft, sizeof(c->flags_dft));
        bytes(c->data_tgt); bytes(c->data_dft); bytes(c->data_spec);
    }
    return XXH64_digest(&hash);
}

bool server_prompt_cache::make_room(size_t bytes, const server_prompt_cache_state * incoming,
        const server_prompt_cache_state * keep) {
    if (!limit_size) { return true; }
    for (;;) {
        const size_t used = size(incoming);
        if (used <= limit_size && bytes <= limit_size - used) { return true; }
        const auto victim = std::find_if(states.begin(), states.end(), [&](const auto & state) { return &state != keep; });
        if (victim == states.end()) {
            last_reason = "snapshot and temporary buffers exceed RAM cache budget";
            return false;
        }
        SRV_WRN("RAM cache eviction: %d tokens, %.3f MiB, draft=%d\n",
                victim->prompt.n_tokens(), victim->size() / (1024.0 * 1024.0), victim->has_draft());
        states.erase(victim);
        ++evictions;
    }
}

server_prompt_restore_result server_prompt_restore_transaction_diagnostic(
        server_prompt_state_view target,
        server_prompt_state_view draft,
        server_prompt_state_view speculative,
        const server_prompt_restore_transaction_io & io,
        server_prompt_restore_timings * timings) {
    if (!io.prepare || !io.commit) {
        return { false, false, SERVER_PROMPT_STATE_MAIN, SERVER_PROMPT_RESTORE_INVALID_IO };
    }
    if (io.restore_target && target.size == 0) {
        return { false, true, SERVER_PROMPT_STATE_MAIN, SERVER_PROMPT_RESTORE_MISSING_REQUIRED_STATE };
    }
    if (io.restore_draft && draft.size == 0) {
        return { false, true, SERVER_PROMPT_STATE_DRAFT, SERVER_PROMPT_RESTORE_MISSING_REQUIRED_STATE };
    }

    const auto prepare = [&](bool enabled, server_prompt_state_kind kind, server_prompt_state_view state) {
        if (enabled) {
            const auto t_start = std::chrono::steady_clock::now();
            const bool prepared = io.prepare(kind, state);
            if (timings) {
                timings->prepare_us += std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t_start).count();
            }
            if (!prepared) {
                return server_prompt_restore_result {
                    false, true, kind, SERVER_PROMPT_RESTORE_PREPARE_REJECTED
                };
            }
        }
        return server_prompt_restore_result {
            true, false, SERVER_PROMPT_STATE_MAIN, SERVER_PROMPT_RESTORE_NONE
        };
    };
    for (const auto & step : {
            std::pair { io.restore_target, SERVER_PROMPT_STATE_MAIN },
            std::pair { io.restore_draft, SERVER_PROMPT_STATE_DRAFT },
            std::pair { io.restore_speculative, SERVER_PROMPT_STATE_SPECULATIVE } }) {
        const server_prompt_state_view state = step.second == SERVER_PROMPT_STATE_MAIN ? target :
                step.second == SERVER_PROMPT_STATE_DRAFT ? draft : speculative;
        const auto result = prepare(step.first, step.second, state);
        if (!result.success) {
            return result;
        }
    }

    // Speculative apply is prepared and no-fail. Memory commits likewise only
    // publish already-validated backend writes and metadata.
    const auto commit = [&](bool enabled, server_prompt_state_kind kind) {
        if (!enabled) {
            return;
        }
        const auto t_start = std::chrono::steady_clock::now();
        io.commit(kind);
        if (timings) {
            timings->commit_us += std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
        }
    };
    commit(io.restore_speculative, SERVER_PROMPT_STATE_SPECULATIVE);
    commit(io.restore_target, SERVER_PROMPT_STATE_MAIN);
    commit(io.restore_draft, SERVER_PROMPT_STATE_DRAFT);
    return { true, false, SERVER_PROMPT_STATE_MAIN, SERVER_PROMPT_RESTORE_NONE };
}

bool server_prompt_restore_transaction(
        server_prompt_state_view target,
        server_prompt_state_view draft,
        server_prompt_state_view speculative,
        const server_prompt_restore_transaction_io & io) {
    return server_prompt_restore_transaction_diagnostic(target, draft, speculative, io).success;
}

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
        server_prompt_restore_timings * timings) {
    using memory_plan_ptr = std::unique_ptr<
            llama_state_seq_restore_plan,
            decltype(&llama_state_seq_restore_plan_free)>;
    using speculative_plan_ptr = std::unique_ptr<
            common_speculative_state_restore_plan,
            decltype(&common_speculative_state_restore_plan_free)>;

    memory_plan_ptr target_plan(nullptr, llama_state_seq_restore_plan_free);
    memory_plan_ptr draft_plan(nullptr, llama_state_seq_restore_plan_free);
    speculative_plan_ptr speculative_plan(nullptr, common_speculative_state_restore_plan_free);

    server_prompt_restore_transaction_io io {
        /*.restore_target =*/ restore_target,
        /*.restore_draft =*/ restore_draft,
        /*.restore_speculative =*/ restore_speculative,
        /*.prepare =*/ [&](server_prompt_state_kind kind, server_prompt_state_view state) {
            if (kind == SERVER_PROMPT_STATE_SPECULATIVE) {
                speculative_plan.reset(common_speculative_prepare_state(
                        speculative, seq_id, state.data, state.size));
                return speculative_plan != nullptr;
            }

            llama_context * ctx = kind == SERVER_PROMPT_STATE_MAIN ? target : draft;
            memory_plan_ptr & plan = kind == SERVER_PROMPT_STATE_MAIN ? target_plan : draft_plan;
            if (ctx == nullptr) {
                return false;
            }
            plan.reset(llama_state_seq_prepare_data_ext(
                    ctx, state.data, state.size, seq_id, flags));
            return plan != nullptr;
        },
        /*.commit =*/ [&](server_prompt_state_kind kind) {
            if (kind == SERVER_PROMPT_STATE_SPECULATIVE) {
                common_speculative_state_restore_plan_commit(speculative_plan.get());
                return;
            }
            memory_plan_ptr & plan = kind == SERVER_PROMPT_STATE_MAIN ? target_plan : draft_plan;
            const size_t expected = kind == SERVER_PROMPT_STATE_MAIN ? target_state.size : draft_state.size;
            GGML_ASSERT(llama_state_seq_restore_plan_commit(plan.get()) == expected);
        },
    };
    return server_prompt_restore_transaction_diagnostic(
            target_state, draft_state, speculative_state, io, timings);
}

bool server_prompt_cache::reserve_transient(size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - transient_bytes) {
        last_reason = "transient buffers exceed RAM cache budget";
        return false;
    }
    if (limit_size && !make_room(bytes)) {
        return false;
    }
    transient_bytes += bytes;
    return true;
}

bool server_prompt_cache::reserve_transient_without_eviction(size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - transient_bytes) {
        last_reason = "transient buffers exceed RAM cache budget";
        return false;
    }
    const size_t used = size(); // includes outstanding transient reservations
    if (used < transient_bytes || bytes > std::numeric_limits<size_t>::max() - used) {
        last_reason = "transient buffers exceed RAM cache budget";
        return false;
    }
    if (limit_size) {
        if (used > limit_size || bytes > limit_size - used) {
            last_reason = "transient buffers exceed RAM cache budget without eviction";
            return false;
        }
    }
    transient_bytes += bytes;
    return true;
}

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
        bool restore_speculative) {
    return server_prompt_restore_transaction_diagnostic(
            target, draft, speculative, seq_id, flags,
            target_state, draft_state, speculative_state,
            restore_target, restore_draft, restore_speculative).success;
}

void server_prompt_cache::release_transient(size_t bytes) {
    transient_bytes = bytes >= transient_bytes ? 0 : transient_bytes - bytes;
}

namespace {
// shortcut: these are the existing native-slot admission estimates, not an
// allocator-enforced quota. Frames and token copies are reserved separately.
uint64_t native_ram_workspace(llama_context * ctx, bool restore) {
    return (restore ? 48ull : 16ull)*1024*1024 + uint64_t(llama_n_ctx_seq(ctx))*(restore ? 512 : 16);
}
struct prompt_cache_reservation {
    server_prompt_cache & cache;
    size_t held = 0;
    explicit prompt_cache_reservation(server_prompt_cache & cache) : cache(cache) {}
    bool add(size_t n, bool evict = false) {
        if (n > SIZE_MAX-held || !(evict ? cache.reserve_transient(n) : cache.reserve_transient_without_eviction(n))) return false;
        held += n;
        return true;
    }
    ~prompt_cache_reservation() { cache.release_transient(held); }
};
}

bool server_prompt_cache::save_native(const server_prompt & prompt, llama_context * ctx, llama_seq_id id,
                                     size_t evaluated, llama_pos pos) {
    if (!limit_size || evaluated > UINT32_MAX) { last_reason = "native RAM cache requires a finite budget"; return false; }
    try {
        prompt_cache_reservation reservation(*this);
        const uint64_t workspace = native_ram_workspace(ctx, false);
        if (workspace > SIZE_MAX || !reservation.add(size_t(workspace), true)) {
            last_reason = "native RAM save workspace exceeds cache budget"; return false;
        }
        size_t bytes = 0;
        auto status = llama_state_seq_native_ram_size(ctx, id, uint32_t(evaluated), workspace, &bytes);
        if (status != LLAMA_NATIVE_RAM_OK) {
            native_context_invalidated |= status == LLAMA_NATIVE_RAM_FAILED_INVALIDATED;
            last_reason = "native RAM size refused or invalidated context"; return false;
        }
        server_prompt_cache_state candidate;
        candidate.native_ram = true;
        candidate.model = llama_get_model(ctx);
        candidate.model_instance = llama_model_mtp_weights_get_info(candidate.model).model_instance;
        candidate.layout_tgt = common_prompt_cache_layout(ctx);
        candidate.pos_tgt = pos;
        for (const auto & c : prompt.checkpoints) {
            if (c->host_only() && c->compatible_tgt(ctx) && c->n_tokens <= int64_t(evaluated) && c->pos_max <= pos)
                candidate.prompt.checkpoints.push_back(c);
        }
        const size_t token_bytes = prompt.tokens.cache_size(true), digest_bytes = prompt.tokens.digest_workspace();
        if (bytes > SIZE_MAX-token_bytes || bytes+token_bytes > SIZE_MAX-digest_bytes ||
                bytes+token_bytes+digest_bytes > SIZE_MAX-candidate.size() ||
                !reservation.add(bytes+token_bytes+digest_bytes+candidate.size(), true)) {
            last_reason = "native RAM frame exceeds cache budget"; return false;
        }
        candidate.prompt.tokens = prompt.tokens.clone_for_cache();
        candidate.prompt.tokens.keep_first(evaluated);
        candidate.data.main.resize(bytes);
        status = llama_state_seq_native_ram_write(ctx, id, uint32_t(evaluated), candidate.data.main.data(),
                candidate.data.main.size(), candidate.native_sha256.data(), workspace);
        if (status != LLAMA_NATIVE_RAM_OK) {
            native_context_invalidated |= status == LLAMA_NATIVE_RAM_FAILED_INVALIDATED;
            last_reason = "native RAM write refused or invalidated context"; return false;
        }
        candidate.checksum = candidate.digest();
        states.push_back(std::move(candidate));
        const auto inserted = std::prev(states.end());
        for (auto it = states.begin(); it != inserted;) {
            if (it->native_ram && it->model == inserted->model && it->model_instance == inserted->model_instance &&
                    it->layout_tgt == inserted->layout_tgt && it->prompt.tokens.size() == evaluated &&
                    it->prompt.tokens.get_common_prefix(inserted->prompt.tokens) == evaluated) it = states.erase(it);
            else ++it;
        }
        last_reason = "native RAM snapshot saved";
        return true;
    } catch (const std::exception & e) { last_reason = e.what(); return false; }
}

bool server_prompt_cache::save(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft,
        common_speculative * spec, llama_seq_id id_slot) {
    last_reason.clear();
    if (prompt.tokens.empty()) {
        last_reason = "empty prompt";
        return false;
    }
    const auto split_p = ctx_tgt->get_cparams().kv_position_split_p;
    const auto native_pos = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot);
    if (llama_n_seq_max(ctx_tgt) > 1 && split_p && native_pos >= llama_pos(split_p)) {
        // Capabilities and native owners belong to the active remote session.
        // Select this slot before deciding whether the native frame is required.
        (void) ctx_tgt->remote_native_kvarn_transient_active_seq(id_slot);
        if (ctx_tgt->remote_attn_backend_failed()) {
            native_context_invalidated = true;
            last_reason = "remote attention backend is invalidated";
            return false;
        }
        if (server_native_ram_cache_route(llama_n_seq_max(ctx_tgt), split_p, native_pos,
                                          ctx_tgt->remote_native_kvarn_records_enabled())) {
            if (ctx_dft || spec || prompt.tokens.has_media()) {
                last_reason = "native RAM cache does not support draft, speculation or media"; return false;
            }
            const size_t evaluated = prompt.tokens.size_up_to_pos(native_pos + 1);
            if (!evaluated || prompt.tokens.pos_next(evaluated) != native_pos + 1) {
                last_reason = "native RAM prompt positions do not match"; return false;
            }
            return save_native(prompt, ctx_tgt, id_slot, evaluated, native_pos);
        }
    }
    llama_synchronize(ctx_tgt);
    if (ctx_dft) { llama_synchronize(ctx_dft); }
    const auto * model = llama_get_model(ctx_tgt);
    const auto info = llama_model_mtp_weights_get_info(model);
    const auto pos_tgt = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot);
    const auto pos_dft = ctx_dft ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), id_slot) : -1;
    const size_t evaluated = prompt.tokens.size_up_to_pos(pos_tgt + 1);
    if (pos_tgt < 0 || !evaluated || prompt.tokens.pos_next(evaluated) != pos_tgt + 1 ||
            (info.managed && prompt.tokens.has_media())) {
        last_reason = "prompt tokens do not cover evaluated positions";
        return false;
    }
    if (info.managed && ctx_dft && !common_speculative_is_ready(spec, id_slot, pos_tgt + 1)) {
        last_reason = "MTP state is not aligned with evaluated target";
        return false;
    }
    const size_t evictions_before = evictions;
    auto failed = [&](const char * reason) {
        last_reason = reason;
        if (evictions != evictions_before) {
            SRV_WRN("snapshot save failed after %zu pressure evictions: %s\n", evictions - evictions_before, reason);
        }
        return false;
    };
    try {
        server_prompt_cache_state candidate;
        candidate.model = model;
        candidate.model_instance = info.model_instance;
        candidate.layout_tgt = common_prompt_cache_layout(ctx_tgt);
        candidate.layout_dft = ctx_dft ? common_prompt_cache_layout(ctx_dft) : "";
        candidate.pos_tgt = pos_tgt;
        candidate.pos_dft = pos_dft;
        if (spec && common_speculative_capture_state(spec, id_slot, candidate.data.spec, pos_tgt) ==
                common_speculative_capture_status::error) {
            return failed("speculative state cannot be safely captured");
        }
        const size_t n_tgt = llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        for (const auto & c : prompt.checkpoints) {
            if (c->host_only() && c->compatible_tgt(ctx_tgt) && c->n_tokens <= (int64_t) evaluated && c->pos_max <= pos_tgt) {
                candidate.prompt.checkpoints.push_back(c);
            } else {
                SRV_WRN("%s", "discarding non-host, incompatible or unevaluated prompt checkpoint\n");
            }
        }
        const size_t tokens_copy = prompt.tokens.cache_size(true);
        const size_t restore_copy = tokens_copy + candidate.prompt.checkpoints.size()*
            (sizeof(std::shared_ptr<const common_prompt_checkpoint>) + 2*sizeof(void *));
        const size_t future_bytes = n_tgt + n_dft + tokens_copy;
        const size_t workspace = std::max(restore_copy, prompt.tokens.digest_workspace());
        if (!n_tgt) { return failed("empty target snapshot"); }
        if (limit_size && (candidate.size() > limit_size ||
                future_bytes > limit_size - candidate.size() || workspace > limit_size - candidate.size() - future_bytes)) {
            return failed("snapshot plus restore workspace exceeds RAM cache budget");
        }
        if (!make_room(future_bytes + prompt.tokens.digest_workspace(), &candidate)) { return failed("snapshot reservation failed"); }
        candidate.prompt.tokens = prompt.tokens.clone_for_cache();
        candidate.prompt.tokens.keep_first(evaluated);
        candidate.data.main.resize(n_tgt);
        candidate.data.drft.resize(n_dft);
        if (llama_state_seq_get_data_ext(ctx_tgt, candidate.data.main.data(), n_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) != n_tgt ||
                (ctx_dft && llama_state_seq_get_data_ext(ctx_dft, candidate.data.drft.data(), n_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) != n_dft)) {
            return failed("snapshot serialization failed");
        }
        candidate.checksum = candidate.digest();
        // Allocate the new list node before removing any replaced source.
        states.push_back(std::move(candidate));
        const auto inserted = std::prev(states.end());
        const auto & published = *inserted;
        // Only identical variants supersede each other. A longer target-only entry cannot replace MTP state.
        for (auto it = states.begin(); it != inserted;) {
            if (it->model == model && it->model_instance == info.model_instance &&
                    it->layout_tgt == published.layout_tgt && it->layout_dft == published.layout_dft &&
                    it->data.spec.empty() == published.data.spec.empty() &&
                    it->prompt.tokens.size() == evaluated &&
                    it->prompt.tokens.get_common_prefix(published.prompt.tokens) == evaluated) {
                it = states.erase(it);
            } else { ++it; }
        }
        return true;
    } catch (const std::exception & e) {
        return failed(e.what());
    }
}

static bool prompt_cache_clear(llama_context * tgt, llama_context * dft, common_speculative * spec, llama_seq_id seq) {
    try {
        if (llama_remote_attn_backend_failed(tgt) || (dft && llama_remote_attn_backend_failed(dft))) return false;
        if (!llama_memory_seq_rm(llama_get_memory(tgt), seq, -1, -1)) return false;
        if (dft && !llama_memory_seq_rm(llama_get_memory(dft), seq, -1, -1)) return false;
        if (llama_remote_attn_backend_failed(tgt) || (dft && llama_remote_attn_backend_failed(dft))) return false;
        return !spec || common_speculative_clear_state(spec, seq);
    } catch (...) {
        return false;
    }
}

server_prompt_cache_result server_prompt_cache::restore_native(server_prompt & prompt,
        const server_prompt_cache_state & state, llama_context * ctx, llama_seq_id id, bool copy_prompt) {
    auto reject = [&](const char * why) { last_reason = why; return server_prompt_cache_result::unchanged; };
    auto invalid = [&](const char * why) { native_context_invalidated = true; return reject(why); };
    if (!limit_size || state.pos_tgt < 0 || state.prompt.tokens.empty() || state.prompt.tokens.has_media() ||
            state.prompt.tokens.pos_next() != state.pos_tgt + 1 ||
            state.pos_tgt >= llama_pos(llama_n_ctx_seq(ctx)) || state.data.main.empty() ||
            state.layout_tgt != common_prompt_cache_layout(ctx)) return reject("native RAM frame is incompatible");
    bool clearing_started = false;
    try {
        prompt_cache_reservation storage(*this);
        const size_t token_bytes = copy_prompt ? state.prompt.tokens.cache_size(true) : 0;
        const size_t digest_bytes = state.prompt.tokens.digest_workspace();
        const size_t checkpoint_bytes = state.prompt.checkpoints.size()*sizeof(void *)*2;
        if (token_bytes > SIZE_MAX-digest_bytes || token_bytes+digest_bytes > SIZE_MAX-checkpoint_bytes ||
                !storage.add(token_bytes+digest_bytes+checkpoint_bytes)) return reject("native RAM token workspace unavailable");
        if (state.digest() != state.checksum) {
            restore_invalid = true;
            return reject("native RAM integrity check failed");
        }
        server_prompt candidate;
        if (copy_prompt) candidate = state.prompt.clone();
        const llama_pos old_pos = llama_memory_seq_pos_max(llama_get_memory(ctx), id);
        std::vector<uint8_t> backup;
        std::array<uint8_t, 32> backup_sha{};
        uint32_t old_evaluated = 0;
        if (old_pos >= 0) {
            const size_t evaluated = prompt.tokens.size_up_to_pos(old_pos+1);
            if (prompt.tokens.has_media() || !evaluated || evaluated > UINT32_MAX ||
                    prompt.tokens.pos_next(evaluated) != old_pos+1) return reject("native RAM destination cannot be backed up");
            old_evaluated = uint32_t(evaluated);
            prompt_cache_reservation save_work(*this);
            const uint64_t workspace = native_ram_workspace(ctx, false);
            if (workspace > SIZE_MAX || !save_work.add(size_t(workspace))) return reject("native RAM backup workspace unavailable");
            size_t bytes = 0;
            auto result = llama_state_seq_native_ram_size(ctx, id, old_evaluated, workspace, &bytes);
            if (result == LLAMA_NATIVE_RAM_FAILED_INVALIDATED) return invalid("native RAM backup size invalidated context");
            if (result != LLAMA_NATIVE_RAM_OK || !storage.add(bytes)) return reject("native RAM destination backup unavailable");
            backup.resize(bytes);
            result = llama_state_seq_native_ram_write(ctx, id, old_evaluated, backup.data(), backup.size(), backup_sha.data(), workspace);
            if (result == LLAMA_NATIVE_RAM_FAILED_INVALIDATED) return invalid("native RAM backup invalidated context");
            if (result != LLAMA_NATIVE_RAM_OK) return reject("native RAM destination backup refused");
        } else if (!prompt.tokens.empty()) return reject("native RAM destination tokens lack resident state");
        const size_t used = size();
        if (used >= limit_size) return reject("native RAM restore scratch unavailable");
        const size_t scratch = limit_size-used;
        prompt_cache_reservation restore_work(*this);
        if (scratch == UINT64_MAX || scratch < native_ram_workspace(ctx, true) || !restore_work.add(scratch))
            return reject("native RAM restore workspace unavailable");
        auto frame = [&](bool old, bool validate) {
            const auto & data = old ? backup : state.data.main;
            const auto * sha = old ? backup_sha.data() : state.native_sha256.data();
            const uint32_t n = old ? old_evaluated : uint32_t(state.prompt.tokens.size());
            if (validate) return llama_state_seq_native_ram_validate(ctx, id, n, data.data(), data.size(), sha, scratch);
            clearing_started = true;
            return llama_state_seq_native_ram_restore(ctx, id, n, data.data(), data.size(), sha, scratch);
        };
        const auto result = server_native_ram_transaction(old_pos >= 0,
            [&](bool old) { return frame(old, true); },
            [&] { clearing_started = true; return llama_memory_seq_rm(llama_get_memory(ctx), id, -1, -1); },
            [&](bool old) { return frame(old, false); });
        if (result == server_native_ram_transaction_result::invalidated) return invalid("native RAM transaction invalidated context");
        if (result != server_native_ram_transaction_result::restored) return reject("native RAM restore cleanly refused");
        if (copy_prompt) prompt = std::move(candidate);
        last_reason = "native RAM snapshot restored";
        return server_prompt_cache_result::hit;
    } catch (const std::exception & e) {
        if (clearing_started) return invalid("native RAM exception after destination clear");
        last_reason = e.what();
        return server_prompt_cache_result::unchanged;
    }
}

server_prompt_cache_result server_prompt_cache::restore(server_prompt & prompt, const server_prompt_cache_state & state,
        llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, llama_seq_id id_slot) {
    return restore_impl(prompt, state, ctx_tgt, ctx_dft, spec, id_slot, true, false);
}

server_prompt_cache_result server_prompt_cache::restore_impl(server_prompt & prompt, const server_prompt_cache_state & state,
        llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, llama_seq_id id_slot,
        bool copy_prompt, bool allow_bootstrap, server_prompt_restore_timings * timings) {
    struct restore_timer {
        server_prompt_restore_timings * timings;
        int64_t started = ggml_time_us();
        bool committing = false;
        void begin_commit() {
            if (timings) { timings->prepare_us += ggml_time_us() - started; }
            started = ggml_time_us();
            committing = true;
        }
        ~restore_timer() {
            if (timings) {
                (committing ? timings->commit_us : timings->prepare_us) += ggml_time_us() - started;
            }
        }
    } timer { timings };
    const auto info = llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt));
    restore_invalid = false;
    auto miss = [&](const char * reason, bool invalid = false) {
        last_reason = reason;
        restore_invalid = invalid;
        return server_prompt_cache_result::miss;
    };
    if (state.model != llama_get_model(ctx_tgt) || state.model_instance != info.model_instance) {
        return miss("snapshot model differs");
    }
    if (state.native_ram) {
        if (ctx_dft || spec) return server_prompt_cache_result::unchanged;
        return restore_native(prompt, state, ctx_tgt, id_slot, copy_prompt);
    }
    const std::string target_layout = common_prompt_cache_layout(ctx_tgt);
    // Native KVarN layout imports preserve the local representation. The
    // transactional reader validates identity, positions and payloads in both
    // directions, including empty overflow and n <= min(P,C) for split->pure.
    // Keep these separate from converted_mode, which requantizes q4 rows.
    const bool native_kvarn_import_mode =
        !common_prompt_cache_layout_reusable(state.layout_tgt, target_layout) &&
        (common_prompt_cache_layout_pure_to_split(state.layout_tgt, target_layout) ||
         common_prompt_cache_layout_split_to_pure(state.layout_tgt, target_layout));
    const bool converted_mode =
        !common_prompt_cache_layout_reusable(state.layout_tgt, target_layout) &&
        common_prompt_cache_layout_convertible(state.layout_tgt, target_layout);
    if (converted_mode && state.prompt.tokens.has_media()) {
        return miss("cannot convert a multimodal prefix");
    }
    if ((!common_prompt_cache_layout_reusable(state.layout_tgt, target_layout) && !converted_mode && !native_kvarn_import_mode) ||
            (!converted_mode && !native_kvarn_import_mode && ctx_dft && state.has_draft() &&
             !common_prompt_cache_layout_reusable(state.layout_dft, common_prompt_cache_layout(ctx_dft)))) {
        return miss("snapshot model or attention layout differs");
    }
    if (state.pos_tgt < 0 || state.prompt.tokens.empty() || state.pos_tgt >= (llama_pos) llama_n_ctx_seq(ctx_tgt) ||
            state.prompt.tokens.size() > llama_n_ctx_seq(ctx_tgt) ||
            (!converted_mode && !native_kvarn_import_mode && ctx_dft && state.has_draft() &&
             state.pos_dft >= (llama_pos) llama_n_ctx_seq(ctx_dft))) {
        return miss("snapshot does not fit destination context");
    }
    if (state.pos_dft < -1 || state.prompt.tokens.pos_next() != state.pos_tgt + 1 ||
            (info.managed && state.prompt.tokens.has_media())) {
        return miss("snapshot tokens and positions disagree", true);
    }
    try {
        const size_t scratch = state.prompt.tokens.digest_workspace();
        if (limit_size && (state.size() > limit_size || scratch > limit_size - state.size())) {
            return miss("snapshot integrity workspace exceeds RAM cache budget");
        }
        if (scratch && !make_room(scratch, &state, &state)) {
            return miss("snapshot integrity workspace exceeds RAM cache budget");
        }
        if (state.data.main.empty() || state.digest() != state.checksum) {
            return miss("snapshot integrity check failed", true);
        }
    } catch (const std::bad_alloc &) { return miss("snapshot integrity allocation failed"); }
      catch (const std::exception & e) { return miss(e.what(), true); }
    const bool bootstrap_only = info.managed && ctx_dft &&
        (converted_mode || native_kvarn_import_mode || !state.has_draft() || state.data.spec.empty());
    if (bootstrap_only && !allow_bootstrap) {
        last_reason = "target-only snapshot requires MTP bootstrap";
        return server_prompt_cache_result::needs_bootstrap;
    }
    server_prompt candidate;
    try {
        // Checkpoints share immutable host buffers; only the token list is copied before live mutation.
        if (copy_prompt) {
            const size_t copy_bytes = state.prompt.tokens.cache_size(true) + state.prompt.checkpoints.size()*
                (sizeof(std::shared_ptr<const common_prompt_checkpoint>) + 2*sizeof(void *));
            if (limit_size && (state.size() > limit_size || copy_bytes > limit_size - state.size())) {
                return miss("restore prompt copy exceeds RAM cache budget");
            }
            if (!make_room(copy_bytes, &state, &state)) {
                return miss("restore prompt copy exceeds RAM cache budget");
            }
            candidate = state.prompt.clone();
            if (converted_mode || native_kvarn_import_mode) {
                // Prompt checkpoints are bound to the source context instance;
                // native layout imports and data conversions must discard them.
                candidate.checkpoints.clear();
            }
        }
    } catch (const std::bad_alloc &) { return miss("restore allocation failed"); }

    // The restore writes into an emptied sequence, so the DESTINATION's resident
    // state is captured first and put back verbatim if the restore is refused.
    // Without this, a rejected restore would silently destroy a previously
    // populated target (KV, positions and recurrent/DeltaNet state) plus its
    // draft/MTP carry. If the resident state cannot be serialized, fail closed
    // BEFORE any mutation instead of destroying what cannot be restored.
    // The restore writes into an emptied sequence, so the DESTINATION's resident
    // state is captured first and put back verbatim if the restore is refused.
    //
    // The capture uses the NATIVE SEQUENCE FILE route (save_file /
    // load_file_streaming) rather than get_data_ext/set_data_ext on purpose:
    // llama_state_seq_set_data_ext cannot rebuild a position-split destination
    // at all (verified: capture -> seq_rm -> set_data_ext returns 0 and loses
    // every position, for both FLAGS_NONE and FLAGS_SELF_CONTAINED), while the
    // streaming file route is the one the disk-restore path uses successfully.
    // A data-path rollback would silently report "destination LOST".
    //
    // Nothing is captured when the destination has no resident state, so the
    // common empty-destination path costs nothing.
    // Disk-backed mixed-state spool, shared with the disk restore path. The
    // reader refuses tmpfs and needs <TMPDIR>/beellama-mixed-state to exist, so
    // a failed resolution means "no restorable representation": the guard then
    // refuses BEFORE mutating instead of claiming a rollback.
    std::string rollback_spool;
    if (!server_mixed_state_spool_dir(rollback_spool)) {
        rollback_spool.clear();
    }

    // The restore writes into an emptied sequence, so the DESTINATION's full
    // resident transaction - target KV, draft KV, common_speculative carry,
    // tokens and checkpoints - is captured first and put back verbatim if the
    // restore is refused. prompt_cache_clear() destroys ALL of those, so a
    // guard that only saved the target would silently lose the draft and the
    // MTP carry on every refusal.
    //
    // The capture uses the NATIVE SEQUENCE FILE route (save_file +
    // load_file_streaming). llama_state_seq_set_data_ext cannot rebuild a
    // position-split destination at all (measured: capture -> seq_rm ->
    // set_data_ext returns 0 and loses every position, for both FLAGS_NONE and
    // FLAGS_SELF_CONTAINED), so a data-path rollback is unusable for split.
    //
    // Empty is decided by POSITIONS AND TOKENS, not by get_size()==0 alone: a
    // size of zero with resident tokens/positions is still resident state.
    struct destination_guard {
        llama_context * tgt;
        llama_context * dft;
        common_speculative * spec;
        llama_seq_id seq;
        std::string spool;                 // disk-backed dir; empty = none usable
        std::vector<llama_token> tgt_tokens, dft_tokens;
        std::vector<uint8_t> tgt_blob, dft_blob;
        std::vector<uint8_t> carry;
        llama_pos carry_pos = -1;
        bool tgt_had_state = false, dft_had_state = false;
        bool captured = false;
        bool carry_captured = false;
        bool carry_present = false;
        bool & context_invalidated;

        // Resident iff the context reports a position range, not merely bytes.
        static bool resident(llama_context * c, llama_seq_id q, llama_tokens & toks) {
            if (!c) {
                return false;
            }
            llama_pos pmax = -1;
            if (!llama_state_rollback::resident_positions(c, q, &pmax)) {
                return false;
            }
            toks.assign((size_t) pmax + 1, 0);
            return true;
        }

        // Capture via the DATA frame the mixed-state reader actually processes.
        // llama_state_seq_save_file is NOT usable here: state_seq_can_save is
        // false for a split destination and it returns 0 silently. The data path
        // round-trips correctly PROVIDED the mixed-state spool is disk-backed and
        // <TMPDIR>/beellama-mixed-state exists.
        static bool capture_one(llama_context * c, llama_seq_id q, const llama_tokens & toks,
                                std::vector<uint8_t> & blob_out) {
            // shared core with server-context: same residency/capture rules
            llama_pos pmax = -1;
            bool had_resident = false;
            std::string err;
            if (!llama_state_rollback::capture_resident(c, q, blob_out, &pmax,
                                                         &had_resident, &err)) {
                blob_out.clear();
                return false;
            }
            return had_resident && !blob_out.empty();
        }

        destination_guard(llama_context * t, llama_context * d, common_speculative * sp, llama_seq_id q,
                          const llama_tokens & resident_tgt, const llama_tokens & resident_dft,
                          std::string spool_dir, bool & invalidated)
            : tgt(t), dft(d), spec(sp), seq(q), spool(std::move(spool_dir)), context_invalidated(invalidated) {
            (void) spool;
            // Residency is decided by POSITIONS. An empty caller token list while
            // positions are resident is INCONSISTENT metadata and must fail closed,
            // never read as "nothing resident".
            tgt_had_state = resident(tgt, seq, tgt_tokens);
            dft_had_state = dft && resident(dft, seq, dft_tokens);
            if (tgt_had_state && resident_tgt.size() < tgt_tokens.size()) {
                return; // inconsistent metadata: caller cannot describe what is resident
            }
            if (dft_had_state && resident_dft.size() < dft_tokens.size()) {
                return;
            }
            // The carry lives outside the KV caches: prompt_cache_clear() resets
            // it, so it must be captured (and be allowed to block mutation) even
            // when both KV sequences are empty.
            if (spec) {
                carry_pos = llama_memory_seq_pos_max(llama_get_memory(tgt), seq);
                const auto carry_status = common_speculative_capture_state(spec, seq, carry, carry_pos);
                carry_captured = carry_status != common_speculative_capture_status::error;
                carry_present = carry_status == common_speculative_capture_status::present;
                if (!carry_captured || (carry_present && carry_pos < 0)) {
                    carry_captured = false;
                    return; // cannot describe the resident carry -> fail closed
                }
            }
            if (!tgt_had_state && !dft_had_state && !carry_present) {
                return; // nothing resident at all
            }
            if (spool.empty()) {
                SRV_WRN("%s\n", "rollback guard: no disk-backed mixed-state spool "
                                 "directory (TMPDIR is tmpfs or missing "
                                 "<TMPDIR>/beellama-mixed-state); refusing before mutation");
                return; // no disk-backed representation available -> fail closed
            }
            // The capture token array must be the real resident list.
            if (tgt_had_state) {
                const size_t want = tgt_tokens.size();
                if (resident_tgt.size() < want) {
                    return;
                }
                tgt_tokens.assign(resident_tgt.begin(), resident_tgt.begin() + want);
            }
            if (dft_had_state) {
                const size_t want = dft_tokens.size();
                if (resident_dft.size() < want) {
                    return;
                }
                dft_tokens.assign(resident_dft.begin(), resident_dft.begin() + want);
            }
            bool ok = true;
            if (tgt_had_state) {
                ok = capture_one(tgt, seq, tgt_tokens, tgt_blob);
                if (!ok) {
                    // state_seq_can_save is false for a split destination, or the
                    // spool write failed; either way there is no representation
                    // and may_mutate() keeps the destination untouched.
                    SRV_WRN("%s\n", "rollback guard: destination state could not be "
                                     "serialized; a refused restore would be refused "
                                     "before mutation");
                }
            }
            if (ok && dft_had_state) {
                ok = capture_one(dft, seq, dft_tokens, dft_blob);
            }
            if (ok && spec && carry_present) {
                carry_pos = llama_memory_seq_pos_max(llama_get_memory(tgt), seq);
            }
            if (!ok) {
                cleanup();
                return;
            }
            captured = (tgt_had_state && !tgt_blob.empty()) ||
                       (dft_had_state && !dft_blob.empty()) || carry_present;
        }

        void cleanup() {
            // No capture files are written (the data path is in-memory), so there
            // are no orphans to remove; the buffers are released here.
            tgt_blob.clear();
            tgt_blob.shrink_to_fit();
            dft_blob.clear();
            dft_blob.shrink_to_fit();
            captured = false;
        }

        ~destination_guard() { cleanup(); }

        // Safe to clear+load only when there was nothing resident, or the full
        // resident transaction was captured and can be streamed back.
        bool may_mutate() const {
            if (spec && !carry_captured) {
                return false;
            }
            if (!tgt_had_state && !dft_had_state && !carry_present) {
                return true; // nothing to lose
            }
            // A carry that exists but was not captured blocks mutation.
            if (carry_present && !carry_captured) {
                return false;
            }
            return captured;
        }

        enum class rollback_result { not_attempted, restored, lost };

        rollback_result rollback() {
            // Always clear first: a refused restore may have left PARTIAL state
            // even when the destination started empty.
            if (!prompt_cache_clear(tgt, dft, spec, seq)) {
                context_invalidated = true;
                return rollback_result::lost;
            }
            if (!captured) {
                return (tgt_had_state || dft_had_state || carry_present)
                        ? rollback_result::lost : rollback_result::not_attempted;
            }
            bool ok = true;
            // Shared core (same bytes + watermark verification the test runs).
            // The speculative carry transaction below stays server-owned.
            if (tgt_had_state && !tgt_blob.empty()) {
                ok = ok && llama_state_rollback::rollback_resident(
                               tgt, seq, tgt_blob, (llama_pos) tgt_tokens.size() - 1) ==
                           llama_state_rollback::rollback_result::restored;
            }
            if (ok && dft_had_state && !dft_blob.empty()) {
                ok = ok && llama_state_rollback::rollback_resident(
                               dft, seq, dft_blob, (llama_pos) dft_tokens.size() - 1) ==
                           llama_state_rollback::rollback_result::restored;
            }
            if (ok && spec && carry_captured) {
                ok = carry_present ? common_speculative_set_state(spec, seq, carry, carry_pos) :
                                     common_speculative_clear_state(spec, seq);
            }
            if (!ok) context_invalidated = true;
            return ok ? rollback_result::restored : rollback_result::lost;
        }
    } guard(ctx_tgt, ctx_dft, spec, id_slot,
            prompt.tokens.get_text_tokens(),
            // The draft follows the target token-for-token in this server, so the
            // same list is the correct description of its resident sequence. The
            // rollback still validates the restored token count and position and
            // reports `lost` rather than claiming success if that is wrong.
            prompt.tokens.get_text_tokens(),
            rollback_spool, native_context_invalidated);

    if (!guard.may_mutate()) {
        return miss("destination state could not be captured for rollback; refusing before mutation");
    }

    timer.begin_commit();
    if (!prompt_cache_clear(ctx_tgt, ctx_dft, spec, id_slot)) {
        native_context_invalidated = true;
        last_reason = "prompt cache destination clear failed; context invalidated";
        return server_prompt_cache_result::unchanged;
    }
    bool target_ok = false;
    if (converted_mode) {
        // The cached payload is a q4 sequence state (data form); the destination
        // needs the KVarN layout. Convert through the streamed q4->KVarN path into
        // a private file and load it straight into the destination context.
        try {
            const auto & tokens = state.prompt.tokens.get_tokens();
            const auto base = std::filesystem::temp_directory_path();
            const auto dir = base / (".adaptive-load-convert-" +
                                     std::to_string(ggml_time_us()));
            if (!std::filesystem::create_directory(dir)) {
                throw std::runtime_error("cannot create private conversion directory");
            }
            struct cleanup {
                std::filesystem::path dir;
                ~cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
            } guard{dir};
            std::filesystem::permissions(dir, std::filesystem::perms::owner_all,
                                         std::filesystem::perm_options::replace);
            const std::string path = (dir / "state.bin").string();
            size_t count = 0;
            std::vector<llama_token> restored(tokens.size());
            const auto layout = common_json::parse(state.layout_tgt);
            const size_t written = llama_state_seq_convert_data_rotated(
                ctx_tgt, state.data.main.data(), state.data.main.size(), 0,
                tokens.data(), tokens.size(), path.c_str(),
                restored.data(), restored.size(), &count,
                layout.at("rotation_k").get<int32_t>(), layout.at("rotation_v").get<int32_t>());
            if (written && count == tokens.size() && restored == tokens) {
                XXH64_state_t hash;
                XXH64_reset(&hash, 0);
                std::ifstream input(path, std::ios::binary);
                std::vector<char> buffer(1024 * 1024);
                for (size_t left = written; left;) {
                    const size_t n = std::min(left, buffer.size());
                    if (!input.read(buffer.data(), n)) {
                        throw std::runtime_error("short converted state read");
                    }
                    XXH64_update(&hash, buffer.data(), n);
                    left -= n;
                }
                const size_t loaded = llama_state_seq_load_file_streaming(
                    ctx_tgt, path.c_str(), id_slot, restored.data(), restored.size(),
                    &count, written, XXH64_digest(&hash));
                target_ok = loaded == written && count == tokens.size() && restored == tokens &&
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot) == state.pos_tgt;
            }
        } catch (const std::exception &) {
            target_ok = false;
        }
    } else {
        target_ok = llama_state_seq_set_data_ext(ctx_tgt, state.data.main.data(), state.data.main.size(), id_slot,
                LLAMA_STATE_SEQ_FLAGS_NONE) == state.data.main.size() &&
            llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot) == state.pos_tgt;
    }
    // A converted load is target-only: the q4 draft/carry cannot cross into the
    // KVarN draft layout, so it is dropped and bootstrap re-syncs it for MTP
    // destinations (bootstrap_only above).
    const bool draft_ok = target_ok && (bootstrap_only || !ctx_dft || !state.has_draft() ||
        (!converted_mode && !native_kvarn_import_mode && llama_state_seq_set_data_ext(ctx_dft, state.data.drft.data(), state.data.drft.size(), id_slot,
            LLAMA_STATE_SEQ_FLAGS_NONE) == state.data.drft.size() &&
         llama_memory_seq_pos_max(llama_get_memory(ctx_dft), id_slot) == state.pos_dft));
    const bool carry_ok = draft_ok && (bootstrap_only || !ctx_dft || state.data.spec.empty() ||
        (!converted_mode && !native_kvarn_import_mode && common_speculative_set_state(spec, id_slot, state.data.spec, state.pos_tgt)));
    if (!target_ok || !draft_ok || !carry_ok) {
        const char * why = !target_ok ? "target restore failed" : !draft_ok ? "draft restore failed" : "MTP carry restore failed";
        // Put the destination back before reporting, and never claim it survived
        // when the rollback itself failed.
        switch (guard.rollback()) {
            case destination_guard::rollback_result::restored:
                return miss(why, true);
            case destination_guard::rollback_result::not_attempted:
                return miss(why, true);
            case destination_guard::rollback_result::lost:
                return miss("restore failed AND the resident destination state was LOST; "
                            "the destination is NOT intact", true);
        }
        return miss(why, true);
    }
    if (copy_prompt) { prompt = std::move(candidate); }
    last_reason = bootstrap_only ? "target-only snapshot restored; MTP bootstrap required" : "snapshot restored";
    return bootstrap_only ? server_prompt_cache_result::needs_bootstrap : server_prompt_cache_result::hit;
}

server_prompt_cache_result server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new,
        llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, llama_seq_id id_slot,
        const server_prompt_cache_state * excluded, server_prompt_restore_timings * timings,
        int32_t reuse_alignment, uint32_t native_rollback_limit,
        const std::vector<common_adapter_lora_info> * lora_new) {
    last_reason = "no better matching snapshot";
    if (tokens_new.empty() || std::none_of(states.begin(), states.end(),
            [&](const auto & state) { return &state != excluded; })) {
        return server_prompt_cache_result::unchanged;
    }
    const auto recurrent_rollback = [](llama_context * ctx) -> uint32_t {
        const auto * model = llama_get_model(ctx);
        return llama_model_is_recurrent(model) || llama_model_is_hybrid(model) ?
                common_context_seq_rm_max_rollback(ctx) : UINT32_MAX;
    };
    uint32_t rollback = recurrent_rollback(ctx_tgt);
    if (ctx_dft) {
        rollback = std::min(rollback, recurrent_rollback(ctx_dft));
    }
    if (rollback != UINT32_MAX) {
        ++rollback; // The last sampled token may not have been decoded yet.
    }
    native_rollback_limit = std::min(native_rollback_limit, rollback);
    const auto info = llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt));
    for (;;) {
    auto best = states.end();
    const bool live_incompatible = prompt.tokens.empty() ||
            (lora_new && lora_should_clear_cache(prompt.lora, *lora_new));
    int best_lcp = live_incompatible ? 0 : prompt.tokens.get_common_prefix(tokens_new);
    float best_keep = live_incompatible ? -1.0f : float(best_lcp) / prompt.tokens.size();
    bool best_complete = ctx_dft && !live_incompatible;
    // Recurrent/hybrid state can only resume at a checkpoint at or below the LCP, so
    // the usable prefix (not the raw LCP) is what a candidate actually saves. Without
    // this, two snapshots with the same LCP tie and the older one (with fewer, earlier
    // checkpoints) wins.
    const auto usable_prefix = [&](const server_prompt & p, int lcp, bool host_only) -> int64_t {
        if (lcp < p.n_tokens() || lcp == (int) tokens_new.size()) {
            int64_t best_ck = 0;
            for (const auto & c : p.checkpoints) {
                if ((!host_only || c->host_only()) && c->n_tokens > 0 && c->n_tokens <= lcp &&
                        c->n_tokens < (int64_t) tokens_new.size() && c->pos_max < lcp) {
                    best_ck = std::max(best_ck, c->n_tokens);
                }
            }
            return best_ck;
        }
        return lcp;
    };
    int64_t best_usable = live_incompatible ? 0 : (info.managed ? usable_prefix(prompt, best_lcp, false) : best_lcp);
    const std::string target_layout = common_prompt_cache_layout(ctx_tgt);
    const std::string draft_layout = ctx_dft ? common_prompt_cache_layout(ctx_dft) : "";
    int rejected_lcp = -1;
    std::string rejected_reason;
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it == excluded || (lora_new && lora_should_clear_cache(it->prompt.lora, *lora_new))) { continue; }
        const int lcp = it->prompt.tokens.get_common_prefix(tokens_new);
        if (!lcp) { continue; }
        if (!server_prompt_candidate_rollback_safe(it->prompt, tokens_new, reuse_alignment, native_rollback_limit)) {
            continue;
        }
        auto reject = [&](const char * reason) {
            if (lcp > rejected_lcp) { rejected_lcp = lcp; rejected_reason = reason; }
        };
        if (it->quarantined) {
            reject("snapshot quarantined after failed restore");
            continue;
        }
        if (it->model != llama_get_model(ctx_tgt) || it->model_instance != info.model_instance) {
            reject("snapshot model differs");
            continue;
        }
        const bool convertible_candidate =
            !common_prompt_cache_layout_reusable(it->layout_tgt, target_layout) &&
            common_prompt_cache_layout_convertible(it->layout_tgt, target_layout);
        if ((!common_prompt_cache_layout_reusable(it->layout_tgt, target_layout) && !convertible_candidate) ||
                (!convertible_candidate && ctx_dft && it->has_draft() &&
                 !common_prompt_cache_layout_reusable(it->layout_dft, draft_layout))) {
            reject("snapshot model or attention layout differs");
            continue;
        }
        if (it->pos_tgt >= (llama_pos) llama_n_ctx_seq(ctx_tgt)) {
            reject("snapshot does not fit destination context");
            continue;
        }
        if (lcp < 0.01*it->prompt.tokens.size()) { continue; }
        // A convertible snapshot can be restored whole if the entire snapshot is a verified prefix,
        // or if the destination KVarN context can cleanly truncate the tail beyond lcp.
        if (convertible_candidate) {
            bool can_truncate = (lcp == (int) it->prompt.tokens.size());
            if (!can_truncate && it->pos_tgt >= 0) {
                const llama_pos group = 128; // KVAR_N_GROUP
                const llama_pos live_group = it->pos_tgt / group;
                const llama_pos earliest_exact = std::max<llama_pos>(0, live_group - 1) * group;
                can_truncate = (lcp >= earliest_exact);
            }
            if (!can_truncate) {
                continue;
            }
        }
        int64_t usable = lcp;
        if (!convertible_candidate && info.managed && (lcp < it->prompt.n_tokens() || lcp == (int) tokens_new.size())) {
            usable = usable_prefix(it->prompt, lcp, true);
            if (usable == 0) {
                reject("matching recurrent prefix has no usable checkpoint");
                continue;
            }
        }
        const bool complete = ctx_dft && it->has_draft() && !it->data.spec.empty();
        const float keep = float(lcp) / it->prompt.tokens.size();
        if (!info.managed) {
            if (keep > best_keep && lcp > best_lcp) {
                best = it;
                best_lcp = lcp;
                best_keep = keep;
            }
            continue;
        }
        // Reuse the longest compatible prefix first; complete MTP state only breaks
        // ties so a short speculative entry cannot hide a much longer bootstrap hit.
        if (usable > best_usable || (usable == best_usable &&
                (lcp > best_lcp || (lcp == best_lcp && complete && !best_complete)))) {
            best = it;
            best_lcp = lcp;
            best_usable = usable;
            best_complete = complete;
        }
    }
    if (best == states.end()) {
        if (rejected_lcp > best_lcp) { last_reason = rejected_reason; }
        return server_prompt_cache_result::unchanged;
    }
    auto result = restore_impl(prompt, *best, ctx_tgt, ctx_dft, spec, id_slot, info.managed, false, timings);
    if (result == server_prompt_cache_result::needs_bootstrap) {
        result = restore_impl(prompt, *best, ctx_tgt, ctx_dft, spec, id_slot, info.managed, true, timings);
    }
    if (best->native_ram && result == server_prompt_cache_result::unchanged && restore_invalid) {
        best->quarantined = true;
        continue;
    }
    if (result == server_prompt_cache_result::miss && restore_invalid) { best->quarantined = true; }
    if (result == server_prompt_cache_result::hit || result == server_prompt_cache_result::needs_bootstrap) {
        if (info.managed) { states.splice(states.end(), states, best); }
        else {
            prompt = std::move(best->prompt);
            states.erase(best);
        }
    }
    return result;
    }
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && accounted_size() > limit_size) {
            SRV_WRN(" - cache accounted-payload limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().accounted_size() / (1024.0 * 1024.0));

            states.pop_front();
            ++evictions;
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(accounted_size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().accounted_size() / (1024.0 * 1024.0));

            states.pop_front();
            ++evictions;
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), accounted_size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.accounted_size() / (1024.0 * 1024.0));
    }
}

bool server_prompt_cache::has_better(
        const server_prompt & prompt,
        const server_tokens & tokens_new,
        size_t live_native_restorable_tokens,
        int32_t reuse_alignment,
        uint32_t native_rollback_limit,
        const std::vector<common_adapter_lora_info> & lora_new) const {
    if (tokens_new.empty() || states.empty()) {
        return false;
    }
    const auto live_plan = server_prompt_plan_reuse(
            prompt, tokens_new, reuse_alignment, live_native_restorable_tokens, false);
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
    const size_t restorable_best = is_empty ? 0 : live_plan.restorable_tokens;
    const float f_keep_best = !is_empty ? float(restorable_best) / prompt.tokens.size() : -1.0f;

    for (const auto & state : states) {
        if (state.quarantined || lora_should_clear_cache(state.prompt.lora, lora_new)) {
            continue;
        }
        const auto plan_cur = server_prompt_plan_reuse(state.prompt, tokens_new, reuse_alignment, 0, true);
        const size_t lcp_cur = plan_cur.lexical_tokens;
        const size_t restorable_cur = plan_cur.restorable_tokens;
        if (lcp_cur == 0) {
            continue;
        }
        const float f_keep_cur = float(lcp_cur) / state.prompt.tokens.size();
        const llama_pos rollback = state.prompt.tokens.pos_next() - state.prompt.tokens.pos_next(lcp_cur);
        if (restorable_cur == 0 && native_rollback_limit != UINT32_MAX &&
                rollback > int64_t(native_rollback_limit)) {
            continue;
        }
        if (f_keep_cur < 0.25f) {
            continue;
        }
        if (restorable_cur > restorable_best ||
                (restorable_cur == restorable_best && f_keep_cur > f_keep_best)) {
            return true;
        }
    }
    return false;
}

static uint32_t prompt_cache_native_rollback_limit(
        llama_context * ctx_tgt, llama_context * ctx_dft, uint32_t native_rollback_limit) {
    const auto recurrent_rollback = [](llama_context * ctx) -> uint32_t {
        if (!ctx) {
            return UINT32_MAX;
        }
        const auto * model = llama_get_model(ctx);
        if (!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)) {
            return UINT32_MAX;
        }
        return common_context_seq_rm_max_rollback(ctx);
    };
    uint32_t rollback = recurrent_rollback(ctx_tgt);
    if (ctx_dft) {
        rollback = std::min(rollback, recurrent_rollback(ctx_dft));
    }
    if (rollback != UINT32_MAX) {
        ++rollback;
    }
    return std::min(native_rollback_limit, rollback);
}

size_t server_prompt_live_native_restorable(const server_prompt & prompt, const server_tokens & requested,
        llama_context * target, llama_context * draft, llama_seq_id id) {
    if (!target) {
        return 0;
    }
    const size_t lcp_len = prompt.tokens.get_common_prefix(requested);
    if (lcp_len == 0) {
        return 0;
    }
    if (lcp_len == prompt.tokens.size()) {
        return lcp_len;
    }
    const llama_pos requested_p0 = prompt.tokens.pos_next(lcp_len);
    llama_pos target_p0 = requested_p0;
    llama_pos target_p1 = -1;
    llama_pos draft_p0 = requested_p0;
    llama_pos draft_p1 = -1;
    const bool target_planned = llama_memory_seq_rm_plan(
            llama_get_memory(target), id, requested_p0, -1,
            &target_p0, &target_p1);
    const bool draft_planned = draft == nullptr || llama_memory_seq_rm_plan(
            llama_get_memory(draft), id, requested_p0, -1,
            &draft_p0, &draft_p1);
    if (!target_planned || !draft_planned || target_p1 >= 0 ||
            (draft != nullptr && draft_p1 >= 0)) {
        return 0;
    }
    const llama_pos common_p0 = draft != nullptr ? std::min(target_p0, draft_p0) : target_p0;
    return common_p0 > 0 && common_p0 <= requested_p0 ?
            prompt.tokens.size_up_to_pos(common_p0) : 0;
}

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && !slot.prompt_cleanup_failed && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task,
        const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache,
        uint32_t native_rollback_limit) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    if (task.id_slot != -1 && !slots.empty()) {
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            if (ret->prompt_cleanup_failed || ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
            update_cache = ret->has_cached_prompts && ret->prompt->tokens.empty();
        }
    }

    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;
        size_t restorable_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && ret && slot.id != ret->id) {
                continue;
            }

            if (slot.is_processing || slot.prompt_cleanup_failed) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            const auto reuse = server_prompt_plan_reuse(*slot.prompt, task.tokens, slot.reuse_alignment,
                    server_prompt_live_native_restorable(*slot.prompt, task.tokens,
                            slot.ctx_tgt, slot.ctx_dft, slot.id), false);
            const size_t restorable = reuse.restorable_tokens;
            const float f_sim_cur = float(restorable) / task.tokens.size();

            SLT_TRC(slot, " - checking restorable sim = %.3f (%zu restorable, %zu lexical/%zu) > %.3f\n",
                    f_sim_cur, restorable, reuse.lexical_tokens, task.tokens.size(), slot_prompt_similarity);

            if ((restorable > restorable_best ||
                    (restorable == restorable_best && f_sim_cur > f_sim_best)) && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;
                restorable_best = restorable;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by restorable prefix, n_restorable = %zu, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        restorable_best, f_sim_best, slot_prompt_similarity, f_keep);
            }

            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    if (task.is_stateless() || !task.params.cache_prompt) {
        return { ret->id, false };
    }

    if (!update_cache && prompt_cache && !prompt_cache->states.empty()) {
        const size_t live = server_prompt_live_native_restorable(
                *ret->prompt, task.tokens, ret->ctx_tgt, ret->ctx_dft, ret->id);
        const uint32_t rollback = prompt_cache_native_rollback_limit(
                ret->ctx_tgt, ret->ctx_dft, native_rollback_limit);
        update_cache = prompt_cache->has_better(*ret->prompt, task.tokens, live, ret->reuse_alignment, rollback, lora);
    }

    return { ret->id, update_cache };
}
