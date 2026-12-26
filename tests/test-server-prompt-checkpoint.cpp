#include "../tools/server/server-task.h"
#include "../tools/server/server-slot-sched.h"

#undef NDEBUG
#include <cassert>
#include <list>
#include <memory>

static constexpr size_t KIB = 1024;

static void speculative_rollback_checkpoint_boundary() {
    constexpr uint32_t reserve = 8;

    assert(!server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_NO, reserve, reserve + 1));
    assert(!server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_PART, reserve, reserve + 1));
    assert( server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_FULL, reserve, 1));
    assert(!server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, reserve, 1));
    assert(!server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, reserve, reserve));
    assert( server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, reserve, reserve + 1));
    assert( server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, 0, 1));

    // Mixed MTP (reserve 2) and n-gram drafts, issue #215. The number of
    // returned tokens includes the next sampled token.
    const auto needs_replay = [](size_t draft, size_t returned) {
        return server_speculative_needs_replay(
                server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, 2, draft),
                draft, returned);
    };
    assert( needs_replay(6, 6));
    assert( needs_replay(32, 31));
    assert( needs_replay(32, 1));
    assert(!needs_replay(32, 33));
    assert(!needs_replay(2, 1));

    llama_tokens accepted = { 9, 8, 7, 6 };
    assert(server_speculative_take_guard_token(accepted, false) == LLAMA_TOKEN_NULL);
    assert(accepted.size() == 4);
    const auto guard_token = server_speculative_take_guard_token(accepted, true);
    assert(guard_token == 6);
    assert((accepted == llama_tokens{ 9, 8, 7 }));
    assert(!needs_replay(accepted.size(), accepted.size() + 1));

    assert(!server_prompt_reuse_requires_checkpoint_search(false, 0, 528));
    assert( server_prompt_reuse_requires_checkpoint_search(false, 512, 512));
    assert( server_prompt_reuse_requires_checkpoint_search(true, 0, 528));

    // A restored entry is only the source of a hit if rollback retained tokens.
    std::string source = "ram";
    server_prompt_cache_commit_source(source, 0);
    assert(source == "none");
    source = "ram";
    server_prompt_cache_commit_source(source, 8);
    assert(source == "ram");
    source = "disk";
    server_prompt_cache_commit_source(source, 0);
    assert(source == "none");

    // A checkpoint may still match the request but extend beyond the restored
    // MTP continuation state. Ordinary checkpoints only need the shared prefix.
    assert(!server_prompt_checkpoint_must_prune(false, 100, 101, 100, 120, 100));
    assert( server_prompt_checkpoint_must_prune(true,  100, 101, 100, 120, 100));
    assert(!server_prompt_checkpoint_must_prune(true,   99, 100, 100, 120, 100));
    assert( server_prompt_checkpoint_must_prune(false,  99, 100, 100,  99, 100));
    assert( server_prompt_checkpoint_must_prune(false, 101, 102, 100, 120, 100));

    assert(server_prompt_reuse_alignment(0) == 1);
    assert(server_prompt_reuse_alignment(128) == 128);
    assert(server_prompt_reuse_alignment(192) == 192);

    assert(server_prompt_checkpoint_boundary(795, 132,   1) == 663);
    assert(server_prompt_checkpoint_boundary(795, 132, 128) == 640);
    assert(server_prompt_checkpoint_boundary(795,   4, 128) == 768);
    assert(server_prompt_checkpoint_boundary(3,     4, 128) == 0);

    assert(server_prompt_checkpoint_interval(131072, 32,    0, 128) == 4096);
    assert(server_prompt_checkpoint_interval(131072, 32, 8192, 128) == 8192);
    assert(server_prompt_checkpoint_interval(120000, 32,    0, 128) == 3840);
    assert(server_prompt_checkpoint_interval(0,      32, 8192, 128) == 0);
    assert(server_prompt_checkpoint_interval(131072,  0, 8192, 128) == 0);

    assert(!server_draft_context_owns_state(false, false));
    assert( server_draft_context_owns_state(true,  false));
    assert(!server_draft_context_owns_state(true,  true));
}

static std::vector<int> physical_checkpoint_tail(
        int64_t total, int batch, const server_prompt_checkpoint_cadence & cadence, bool mtp = false) {
    const int64_t begin = total - total % 512 - 512;
    std::vector<int> result;
    for (int64_t pos = begin; pos < total;) {
        int64_t end = std::min(total, pos + batch);
        for (int offset : cadence.offsets) {
            if ((offset == 1 && !mtp) || (offset == 4 && mtp)) continue;
            const auto boundary = server_prompt_checkpoint_boundary(total, cadence.n_last(offset), 128);
            if (boundary > pos && boundary < end) end = boundary;
        }
        for (int64_t physical = pos; physical < end;) {
            const int n = int(std::min<int64_t>(256, end - physical));
            result.push_back(n);
            physical += n;
        }
        pos = end;
    }
    return result;
}

static void kvarn_checkpoint_cadence_preserves_production_compute_shapes() {
    const server_prompt_checkpoint_cadence production(256, 256, 256, 128);
    const server_prompt_checkpoint_cadence control(512, 256, 256, 128);
    const server_prompt_checkpoint_cadence wavefront(512, 512, 256, 128);
    // A non-reduced B512/UB256 now keeps the logical cap; the wavefront parent
    // still preserves the B256/UB256 physical seam.
    const server_prompt_checkpoint_cadence legacy_control(512, 256, 256, 1);
    for (int64_t total : {102400, 130560}) {
        assert((physical_checkpoint_tail(total, 256, production) == std::vector<int>{256, 128, 128}));
        assert((physical_checkpoint_tail(total, 512, legacy_control) == std::vector<int>{128, 256, 128}));
        assert((physical_checkpoint_tail(total, 512, control) == std::vector<int>{128, 256, 128}));
    }
    for (int64_t total = 102400; total < 103424; ++total) {
        for (bool mtp : {false, true}) {
            const auto expected = physical_checkpoint_tail(total, 256, production, mtp);
            assert(physical_checkpoint_tail(total, 512, wavefront, mtp) == expected);
            assert(physical_checkpoint_tail(total, 512, control, mtp) ==
                   physical_checkpoint_tail(total, 512, legacy_control, mtp));
        }
        for (int64_t processed = total - 512; processed <= total; ++processed) {
            assert(production.near_end(total, processed) == control.near_end(total, processed));
            assert(production.near_end(total, processed) == wavefront.near_end(total, processed));
        }
    }
    // Standard non-KVarN checkpointing retains its original cap and UB policy.
    const server_prompt_checkpoint_cadence ordinary(2048, 512, 256, 1);
    assert(ordinary.ubatch == 512 && ordinary.batch_cap == 2048);
    assert(ordinary.n_last(516) == 516);
    const server_prompt_checkpoint_cadence ordinary_equal(2048, 512, 512, 1);
    assert(ordinary_equal.ubatch == 512 && ordinary_equal.batch_cap == 2048);
}

static std::vector<int> qwen_checkpoint_tail(
        const server_prompt_checkpoint_cadence & cadence, bool mtp, int legacy_cap = 0) {
    constexpr int64_t total = 19456;
    constexpr int batch = 2048;
    constexpr int physical = 512;
    std::vector<int> result;
    for (int64_t pos = 18432; pos < total;) {
        int64_t end = std::min<int64_t>(total, pos + batch);
        for (int offset : cadence.offsets) {
            if ((offset == 1 && !mtp) || (offset == 4 && mtp)) continue;
            const int n_last = legacy_cap > 0 ? std::min(legacy_cap, offset) : cadence.n_last(offset);
            const auto boundary = server_prompt_checkpoint_boundary(total, n_last, 128);
            if (boundary > pos && boundary < end) end = boundary;
        }
        for (int64_t p = pos; p < end;) {
            const int n = int(std::min<int64_t>(physical, end - p));
            result.push_back(n);
            p += n;
        }
        pos = end;
    }
    return result;
}

static void kvarn_local_checkpoint_uses_logical_batch_when_ubatch_is_not_reduced() {
    const server_prompt_checkpoint_cadence local(2048, 512, 512, 128);
    assert(local.ubatch == 512 && local.batch_cap == 2048);
    assert(local.n_last(516) == 516 && local.n_last(4) == 4 && local.n_last(1) == 1);
    assert(server_prompt_checkpoint_boundary(19456, local.n_last(516), 128) == 18816);
    assert(server_prompt_checkpoint_boundary(19456, local.n_last(4), 128) == 19328);
    assert(server_prompt_checkpoint_boundary(19456, local.n_last(1), 128) == 19328);
    assert(server_prompt_checkpoint_boundary(19456, 512, 128) == 18944);
    assert(!local.near_end(19456, 18944) && local.near_end(19456, 18945));
    for (bool mtp : {false, true}) {
        assert((qwen_checkpoint_tail(local, mtp) == std::vector<int>{384, 512, 128}));
        assert((qwen_checkpoint_tail(local, mtp, 512) == std::vector<int>{512, 384, 128}));
    }

    const server_prompt_checkpoint_cadence small_batch(128, 512, 512, 128);
    const server_prompt_checkpoint_cadence small_wavefront_batch(128, 512, 256, 128);
    assert(small_batch.batch_cap == 128 && small_batch.n_last(516) == 128);
    assert(small_wavefront_batch.batch_cap == 128 && small_wavefront_batch.n_last(260) == 128);
    const server_prompt_checkpoint_cadence wavefront(512, 512, 256, 128);
    assert(wavefront.ubatch == 256 && wavefront.batch_cap == 256 && wavefront.n_last(260) == 256);
    const server_prompt_checkpoint_cadence other_reduction(2048, 512, 128, 128);
    assert(other_reduction.ubatch == 128 && other_reduction.batch_cap == 128 &&
           other_reduction.n_last(132) == 128);
}

static server_prompt make_prompt(const llama_tokens & tokens) {
    server_prompt prompt;
    prompt.tokens = server_tokens(tokens, false);
    return prompt;
}

static std::shared_ptr<common_prompt_checkpoint> make_checkpoint(
        int64_t n_tokens, llama_pos pos_max, size_t data_tgt_bytes) {
    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    ckpt->n_tokens = n_tokens;
    ckpt->pos_max = pos_max;
    ckpt->data_tgt.resize(data_tgt_bytes);
    return ckpt;
}

static common_memory_seq_rm_result test_seq_rm_suffix(
        llama_seq_id seq_id,
        llama_pos requested_p0,
        const server_tokens & prompt_tokens,
        const common_memory_seq_rm_io & io,
        llama_pos & planned_p0) {
    const auto normalize_p0 = [&](llama_pos value) {
        return value > 0 ? prompt_tokens.pos_next(prompt_tokens.size_up_to_pos(value)) : value;
    };
    return common_memory_seq_rm_suffix(seq_id, requested_p0, io, normalize_p0, planned_p0);
}

static void restore_transaction_validation_failures_are_atomic() {
    const server_prompt_state_view states[] = {
        { reinterpret_cast<const uint8_t *>("target"), 6 },
        { reinterpret_cast<const uint8_t *>("draft"), 5 },
        { reinterpret_cast<const uint8_t *>("spec"), 4 },
    };
    const server_prompt_state_kind kinds[] = {
        SERVER_PROMPT_STATE_MAIN,
        SERVER_PROMPT_STATE_DRAFT,
        SERVER_PROMPT_STATE_SPECULATIVE,
    };

    for (const auto failed_kind : kinds) {
        int prepared = 0;
        int committed = 0;
        server_prompt_restore_transaction_io io {
            /*.restore_target =*/ true,
            /*.restore_draft =*/ true,
            /*.restore_speculative =*/ true,
            /*.prepare =*/ [&](server_prompt_state_kind kind, server_prompt_state_view) {
                ++prepared;
                return kind != failed_kind;
            },
            /*.commit =*/ [&](server_prompt_state_kind) { ++committed; },
        };
        assert(!server_prompt_restore_transaction(states[0], states[1], states[2], io));
        assert(prepared >= 1 && prepared <= 3);
        assert(committed == 0);
    }
}

static void restore_transaction_validation_failure_identifies_prepare_leg() {
    const server_prompt_state_view states[] = {
        { reinterpret_cast<const uint8_t *>("target"), 6 },
        { reinterpret_cast<const uint8_t *>("draft"), 5 },
        { reinterpret_cast<const uint8_t *>("spec"), 4 },
    };
    const server_prompt_state_kind kinds[] = {
        SERVER_PROMPT_STATE_MAIN,
        SERVER_PROMPT_STATE_DRAFT,
        SERVER_PROMPT_STATE_SPECULATIVE,
    };

    for (const auto failed_kind : kinds) {
        int committed = 0;
        server_prompt_restore_transaction_io io {
            /*.restore_target =*/ true,
            /*.restore_draft =*/ true,
            /*.restore_speculative =*/ true,
            /*.prepare =*/ [&](server_prompt_state_kind kind, server_prompt_state_view) {
                return kind != failed_kind;
            },
            /*.commit =*/ [&](server_prompt_state_kind) { ++committed; },
        };
        const auto result = server_prompt_restore_transaction_diagnostic(
                states[0], states[1], states[2], io);
        assert(!result.success);
        assert(result.component == failed_kind);
        assert(result.reason == SERVER_PROMPT_RESTORE_PREPARE_REJECTED);
        assert(committed == 0);
    }
}

static void restore_transaction_draft_failure_commits_nothing() {
    const server_prompt_state_view main_state = { reinterpret_cast<const uint8_t *>("main"), 6 };
    const server_prompt_state_view draft_state = { reinterpret_cast<const uint8_t *>("drft"), 8 };

    bool restored_main = false;
    bool restored_draft = false;
    server_prompt_restore_transaction_io io {
        /*.restore_target =*/ true,
        /*.restore_draft =*/ true,
        /*.restore_speculative =*/ false,
        /*.prepare =*/ [&](server_prompt_state_kind kind, server_prompt_state_view state) {
            if (kind == SERVER_PROMPT_STATE_MAIN) {
                return state.data == main_state.data && state.size == main_state.size;
            }
            return state.data != draft_state.data || state.size != draft_state.size;
        },
        /*.commit =*/ [&](server_prompt_state_kind kind) {
            if (kind == SERVER_PROMPT_STATE_MAIN) {
                restored_main = true;
            } else {
                restored_draft = true;
            }
        },
    };

    assert(!server_prompt_restore_transaction(main_state, draft_state, {}, io));
    assert(!restored_main && !restored_draft);
}

static void prompt_cache_ranks_safe_restorable_prefix_before_lexical_lcp() {
    // The live slot has the larger lexical prefix (3), but no durable checkpoint
    // at the divergent boundary.  A checkpoint that covers the whole prefix (2)
    // is restorable and must win despite its shorter lexical LCP.
    server_prompt current = make_prompt({1, 2, 3, 4});
    current.checkpoints.push_back(make_checkpoint(2, 2, 16));
    server_tokens requested(llama_tokens {1, 2, 3, 9}, false);

    const auto plan = server_prompt_plan_reuse(current, requested, 1, 0, false);
    assert(plan.lexical_tokens == 3);
    assert(plan.restorable_tokens == 2);
    assert(plan.reason == SERVER_PROMPT_REUSE_CHECKPOINT);
}

static void prompt_cache_self_contained_wins_over_native() {
    server_prompt current = make_prompt({1, 2, 3, 4});
    server_tokens requested(llama_tokens {1, 2, 3, 4, 9}, false);

    // A large native restorable prefix exists, but the RAM prompt fully covers
    // the requested prefix, so the self-contained prefix wins.
    const auto plan = server_prompt_plan_reuse(current, requested, 1, 3, true);
    assert(plan.lexical_tokens == 4);
    assert(plan.restorable_tokens == 4);
    assert(plan.reason == SERVER_PROMPT_REUSE_SELF_CONTAINED);
}

static void prompt_cache_checkpoint_must_respect_alignment_and_position() {
    server_prompt current = make_prompt({1, 2, 3, 4, 5, 6});
    current.checkpoints.push_back(make_checkpoint(2, 2, 16));     // misaligned (alignment 4): rejected
    current.checkpoints.push_back(make_checkpoint(4, 4, 16));     // aligned, pos_max in range: accepted
    current.checkpoints.push_back(make_checkpoint(6, 8, 16));     // aligned but pos_max past the requested boundary: rejected
    server_tokens requested(llama_tokens {1, 2, 3, 4, 5, 9}, false);

    const auto plan = server_prompt_plan_reuse(current, requested, 4, 0, false);
    assert(plan.lexical_tokens == 5);
    assert(plan.restorable_tokens == 4);
    assert(plan.reason == SERVER_PROMPT_REUSE_CHECKPOINT);
}

static void slot_save_prefers_only_the_last_aligned_checkpoint() {
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;
    checkpoints.push_back(make_checkpoint(512,  512, 16));
    checkpoints.push_back(make_checkpoint(6656, 6656, 16));

    // an unaligned live state is persisted from the newest aligned checkpoint, so a later
    // request whose prefix stops short of the live tail still restores without a rollback
    const auto aligned = server_prompt_save_aligned_checkpoint(checkpoints, 6734, 128);
    assert(aligned && aligned->n_tokens == 6656);

    // no checkpoint on the boundary itself: the newest one below it is still the closest
    // state the memory can be rolled back to
    const auto older = server_prompt_save_aligned_checkpoint(checkpoints, 6800, 128);
    assert(older && older->n_tokens == 6656);

    // an already-aligned live state is saved as-is, with no rollback at all
    assert(!server_prompt_save_aligned_checkpoint(checkpoints, 6656, 128));

    // without KVarN there is no descriptor boundary to honour
    assert(!server_prompt_save_aligned_checkpoint(checkpoints, 6734, 1));

    // a checkpoint carrying no target bytes cannot be restored, so it is not eligible
    std::list<std::shared_ptr<const common_prompt_checkpoint>> empty_data;
    empty_data.push_back(make_checkpoint(6656, 6656, 0));
    assert(!server_prompt_save_aligned_checkpoint(empty_data, 6734, 128));

    // and neither is a checkpoint that sits past the boundary
    std::list<std::shared_ptr<const common_prompt_checkpoint>> too_new;
    too_new.push_back(make_checkpoint(6784, 6784, 16));
    assert(!server_prompt_save_aligned_checkpoint(too_new, 6734, 128));
}

static void prompt_cache_respects_native_rollback_limit() {
    for (const uint32_t limit : {0u, 1u, UINT32_MAX}) {
        for (const bool checkpoint : {false, true}) {
            server_prompt saved = make_prompt({1, 2, 3, 4, 5});
            if (checkpoint) {
                saved.checkpoints.push_back(make_checkpoint(1, 0, 16));
            }
            server_tokens requested(llama_tokens {1, 2, 9}, false);
            const bool useful = checkpoint || limit == UINT32_MAX;
            assert(server_prompt_candidate_rollback_safe(saved, requested, 1, limit) == useful);
        }
    }
    const server_prompt saved = make_prompt({1, 2, 3, 4, 5});
    const server_tokens requested(llama_tokens {1, 2, 9}, false);
    assert(!server_prompt_candidate_rollback_safe(saved, requested, 1, 2));
    assert(server_prompt_candidate_rollback_safe(saved, requested, 1, 3));
}

static void prompt_cache_does_not_restore_just_admitted_live_state() {
    server_prompt_cache cache(1, 0);
    server_prompt current = make_prompt({1, 2, 3, 4});
    server_prompt_data data;
    data.main = {0x2a};
    cache.states.emplace_back();
    cache.states.back().prompt = current.clone();
    cache.states.back().data = std::move(data);
    const auto * admitted = &cache.states.back();

    server_tokens requested(llama_tokens {1, 2, 9}, false);
    assert(cache.load(current, requested, nullptr, nullptr, nullptr, 0, admitted) ==
            server_prompt_cache_result::unchanged);
    assert(cache.restore_attempts == 0);
    assert(current.tokens.size() == 4);
}

static void checkpoint_failed_target_save_cannot_reuse_stale_bytes() {
    common_prompt_checkpoint checkpoint;
    checkpoint.data_tgt.resize(32, 0x5a);

    checkpoint.update_tgt(nullptr, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

    assert(checkpoint.data_tgt.empty());
    assert(checkpoint.empty());
}

static void speculative_draft_rollback_uses_draft_axis_and_recovers() {
    assert(server_speculative_draft_rollback_p0(4096, 63) == 4096);
    assert(server_speculative_draft_rollback_p0(0, 63) == 64);

    std::vector<std::pair<llama_pos, llama_pos>> removals;
    server_speculative_draft_rollback_io exact_io {
        /*.plan =*/ {},
        /*.remove =*/ [&](llama_pos p0, llama_pos p1) {
            removals.emplace_back(p0, p1);
            return true;
        },
    };
    llama_pos applied_p0 = -1;
    assert(server_speculative_draft_rollback(4096, exact_io, applied_p0) ==
            SERVER_SPECULATIVE_DRAFT_ROLLBACK_EXACT);
    const std::vector<std::pair<llama_pos, llama_pos>> exact_expected = {{4096, -1}};
    assert(applied_p0 == 4096 && removals == exact_expected);

    removals.clear();
    server_speculative_draft_rollback_io widened_io {
        /*.plan =*/ [](llama_pos p0, llama_pos p1, llama_pos & planned_p0, llama_pos & planned_p1) {
            assert(p0 == 4096 && p1 == -1);
            planned_p0 = 3968;
            planned_p1 = -1;
            return true;
        },
        /*.remove =*/ [&](llama_pos p0, llama_pos p1) {
            removals.emplace_back(p0, p1);
            return p0 == 3968 && p1 == -1;
        },
    };
    assert(server_speculative_draft_rollback(4096, widened_io, applied_p0) ==
            SERVER_SPECULATIVE_DRAFT_ROLLBACK_WIDENED);
    assert(applied_p0 == 3968);
    const std::vector<std::pair<llama_pos, llama_pos>> widened_expected = {{4096, -1}, {3968, -1}};
    assert(removals == widened_expected);

    removals.clear();
    server_speculative_draft_rollback_io clear_io {
        /*.plan =*/ [](llama_pos, llama_pos, llama_pos & planned_p0, llama_pos & planned_p1) {
            planned_p0 = -1;
            planned_p1 = -1;
            return true;
        },
        /*.remove =*/ [&](llama_pos p0, llama_pos p1) {
            removals.emplace_back(p0, p1);
            return p0 == -1 && p1 == -1;
        },
    };
    assert(server_speculative_draft_rollback(4096, clear_io, applied_p0) ==
            SERVER_SPECULATIVE_DRAFT_ROLLBACK_CLEARED);
    assert(applied_p0 == -1);
    const std::vector<std::pair<llama_pos, llama_pos>> clear_expected = {{4096, -1}, {-1, -1}};
    assert(removals == clear_expected);

    server_speculative_draft_rollback_io failed_io {
        /*.plan =*/ [](llama_pos, llama_pos, llama_pos & planned_p0, llama_pos & planned_p1) {
            planned_p0 = 3968;
            planned_p1 = -1;
            return true;
        },
        /*.remove =*/ [](llama_pos, llama_pos) { return false; },
    };
    assert(server_speculative_draft_rollback(4096, failed_io, applied_p0) ==
            SERVER_SPECULATIVE_DRAFT_ROLLBACK_FAILED);
}

static void server_unsupported_removal_falls_back_to_full_reprocess() {
    server_tokens prompt_tokens(llama_tokens(5626, 1), false);
    int partial_removals = 0;
    int full_clears = 0;
    common_memory_seq_rm_io io {
        /*.has_draft =*/ true,
        /*.plan =*/ [](common_memory_context_kind kind, llama_seq_id, llama_pos, llama_pos,
                       llama_pos & planned_p0, llama_pos & planned_p1) {
            if (kind == COMMON_MEMORY_CONTEXT_DRAFT) {
                return false;
            }
            planned_p0 = 5504;
            planned_p1 = -1;
            return true;
        },
        /*.can_remove =*/ [](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos) { return true; },
        /*.remove =*/ [&](common_memory_context_kind, llama_seq_id, llama_pos p0, llama_pos p1) {
            if (p0 == -1 && p1 == -1) {
                ++full_clears;
            } else {
                ++partial_removals;
            }
            return true;
        },
    };
    llama_pos planned_p0 = -1;
    const auto result = test_seq_rm_suffix(0, 5626, prompt_tokens, io, planned_p0);
    assert(result == COMMON_MEMORY_SEQ_RM_FULL_REPROCESS);
    assert(planned_p0 == 0);
    assert(partial_removals == 0);
    assert(full_clears == 2);
}

static void server_post_preflight_mutation_failure_clears_both_contexts() {
    server_tokens prompt_tokens(llama_tokens(5626, 1), false);
    bool main_partial = false;
    bool draft_partial = false;
    bool main_cleared = false;
    bool draft_cleared = false;
    common_memory_seq_rm_io io {
        /*.has_draft =*/ true,
        /*.plan =*/ [](common_memory_context_kind, llama_seq_id, llama_pos p0, llama_pos p1,
                       llama_pos & planned_p0, llama_pos & planned_p1) {
            planned_p0 = p0;
            planned_p1 = p1;
            return true;
        },
        /*.can_remove =*/ [](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos) { return true; },
        /*.remove =*/ [&](common_memory_context_kind kind, llama_seq_id, llama_pos p0, llama_pos p1) {
            if (p0 == -1 && p1 == -1) {
                (kind == COMMON_MEMORY_CONTEXT_TARGET ? main_cleared : draft_cleared) = true;
                return true;
            }
            if (kind == COMMON_MEMORY_CONTEXT_TARGET) {
                main_partial = true;
                return true;
            }
            draft_partial = true;
            return false;
        },
    };
    llama_pos planned_p0 = -1;
    const auto result = test_seq_rm_suffix(0, 5626, prompt_tokens, io, planned_p0);
    assert(result == COMMON_MEMORY_SEQ_RM_FULL_REPROCESS);
    assert(planned_p0 == 0);
    assert(main_partial && draft_partial);
    assert(main_cleared && draft_cleared);
}

static void server_failed_recovery_reports_mutation_failure() {
    server_tokens prompt_tokens(llama_tokens(16, 1), false);
    bool target_clear = false;
    bool draft_clear = false;
    const common_memory_seq_rm_io io {
        /*.has_draft =*/ true,
        /*.plan =*/ [](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos,
                       llama_pos &, llama_pos &) { return false; },
        /*.can_remove =*/ [](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos) { return false; },
        /*.remove =*/ [&](common_memory_context_kind kind, llama_seq_id, llama_pos p0, llama_pos p1) {
            assert(p0 == -1 && p1 == -1);
            if (kind == COMMON_MEMORY_CONTEXT_TARGET) { target_clear = true; return false; }
            draft_clear = true;
            return true;
        },
    };
    llama_pos planned_p0 = -1;
    assert(test_seq_rm_suffix(0, 8, prompt_tokens, io, planned_p0) == COMMON_MEMORY_SEQ_RM_MUTATION_FAILED);
    assert(target_clear && draft_clear && planned_p0 == -1);
}

static void server_planned_removal_preserves_atomic_media_chunks() {
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    server_tokens prompt_tokens(chunks, true);

    const llama_pos requested_p0 = prompt_tokens.pos_next();
    const llama_pos inside_media = 6;
    const llama_pos media_end = prompt_tokens.pos_next(prompt_tokens.size_up_to_pos(inside_media));
    assert(media_end > inside_media);

    llama_pos removed_p0 = -1;
    common_memory_seq_rm_io io {
        /*.has_draft =*/ false,
        /*.plan =*/ [&](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos,
                       llama_pos & planned_p0, llama_pos & planned_p1) {
            planned_p0 = inside_media;
            planned_p1 = -1;
            return true;
        },
        /*.can_remove =*/ [](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos) { return true; },
        /*.remove =*/ [&](common_memory_context_kind, llama_seq_id, llama_pos p0, llama_pos) {
            removed_p0 = p0;
            return true;
        },
    };

    llama_pos planned_p0 = -1;
    const auto result = test_seq_rm_suffix(0, requested_p0, prompt_tokens, io, planned_p0);
    assert(result == COMMON_MEMORY_SEQ_RM_APPLIED);
    assert(planned_p0 == media_end);
    assert(removed_p0 == media_end);
}

static void cache_phase_timings_are_public() {
    server_slot_stats stats;
    stats.cache_slot_ms = 12.5;
    stats.cache_ram_save_ms = 3.0;
    stats.cache_ram_load_ms = 7.0;
    stats.cache_ram_restore_prepare_ms = 5.0;
    stats.cache_ram_restore_commit_ms = 2.0;
    stats.cache_ram_update_ms = 0.5;
    stats.cache_checkpoint_restore_ms = 2.0;
    stats.cache_checkpoint_prepare_ms = 1.5;
    stats.cache_checkpoint_commit_ms = 0.5;

    const auto value = stats.to_json();
    assert(value.at("cache_slot_ms") == 12.5);
    assert(value.at("cache_ram_save_ms") == 3.0);
    assert(value.at("cache_ram_load_ms") == 7.0);
    assert(value.at("cache_ram_restore_prepare_ms") == 5.0);
    assert(value.at("cache_ram_restore_commit_ms") == 2.0);
    assert(value.at("cache_ram_update_ms") == 0.5);
    assert(value.at("cache_checkpoint_restore_ms") == 2.0);
    assert(value.at("cache_checkpoint_prepare_ms") == 1.5);
    assert(value.at("cache_checkpoint_commit_ms") == 0.5);
}

static void prompt_cache_accounting_shares_checkpoint_bytes() {
    server_prompt source = make_prompt({7, 8, 9});
    source.checkpoints.push_back(make_checkpoint(3, 3, 200*KIB));
    server_prompt_cache cache(0, 0);
    server_prompt_cache_state first;
    first.prompt = source.clone();
    first.data.main.resize(10*KIB);
    server_prompt_cache_state second;
    second.prompt = source.clone();
    second.data.main.resize(20*KIB);
    cache.states.push_back(std::move(first));
    cache.states.push_back(std::move(second));
    // 200 KiB checkpoint counted once (shared), plus 10 + 20 KiB payloads.
    assert(cache.accounted_size() == 230*KIB);
}

static void prompt_cache_make_room_evicts_until_budget_fits() {
    server_prompt_cache cache(1, 0);
    server_prompt_cache_state existing;
    existing.prompt = make_prompt({1, 2});
    existing.data.main.resize(700*KIB);
    cache.states.push_back(std::move(existing));

    assert(cache.make_room(600*KIB));
    assert(cache.states.empty());
    assert(cache.accounted_size() == 0);
}

static void prompt_cache_make_room_keeps_kept_state() {
    server_prompt_cache cache(1, 0);
    server_prompt_cache_state victim;
    victim.prompt = make_prompt({1, 2});
    victim.data.main.resize(900*KIB);
    cache.states.push_back(std::move(victim));

    server_prompt_cache_state existing;
    existing.prompt = make_prompt({3, 4});
    existing.data.main.resize(200*KIB);
    cache.states.push_back(std::move(existing));

    server_prompt_cache_state incoming;
    incoming.prompt = make_prompt({5, 6});
    incoming.data.main.resize(100*KIB);

    // 1.2 MiB live + incoming exceed the 1 MiB budget; the evictable victim
    // goes, the kept state survives and the incoming fits.
    assert(cache.make_room(100*KIB, &incoming, &cache.states.back()));
    assert(cache.states.size() == 1);
    assert(cache.accounted_size() == 200*KIB);
}

static void prompt_cache_make_room_fails_when_single_state_exceeds_budget() {
    server_prompt_cache cache(1, 0);
    server_prompt_cache_state existing;
    existing.prompt = make_prompt({1, 2});
    existing.data.main.resize(100*KIB);
    cache.states.push_back(std::move(existing));

    server_prompt current = make_prompt({3, 4});
    current.checkpoints.push_back(make_checkpoint(4, 4, 200*KIB));

    assert(!cache.make_room(1000*KIB, nullptr, &cache.states.back()));
    assert(cache.states.size() == 1);
    assert(cache.accounted_size() == 100*KIB);
}

int main() {
    kvarn_checkpoint_cadence_preserves_production_compute_shapes();
    kvarn_local_checkpoint_uses_logical_batch_when_ubatch_is_not_reduced();
    prompt_cache_ranks_safe_restorable_prefix_before_lexical_lcp();
    prompt_cache_respects_native_rollback_limit();
    prompt_cache_does_not_restore_just_admitted_live_state();
    prompt_cache_self_contained_wins_over_native();
    prompt_cache_checkpoint_must_respect_alignment_and_position();
    restore_transaction_validation_failures_are_atomic();
    restore_transaction_draft_failure_commits_nothing();
    restore_transaction_validation_failure_identifies_prepare_leg();
    speculative_rollback_checkpoint_boundary();
    checkpoint_failed_target_save_cannot_reuse_stale_bytes();
    slot_save_prefers_only_the_last_aligned_checkpoint();
    speculative_draft_rollback_uses_draft_axis_and_recovers();
    server_unsupported_removal_falls_back_to_full_reprocess();
    server_failed_recovery_reports_mutation_failure();
    server_post_preflight_mutation_failure_clears_both_contexts();
    server_planned_removal_preserves_atomic_media_chunks();
    cache_phase_timings_are_public();
    prompt_cache_accounting_shares_checkpoint_bytes();
    prompt_cache_make_room_evicts_until_budget_fits();
    prompt_cache_make_room_keeps_kept_state();
    prompt_cache_make_room_fails_when_single_state_exceeds_budget();
    {
        common_prompt_checkpoint ckpt;
        ckpt.n_tokens = 3;
        ckpt.pos_min = 1;
        ckpt.pos_max = 2;
        ckpt.data_tgt.resize(128);
        ckpt.data_dft.resize(64);
        ckpt.data_spec.resize(32);
        assert(ckpt.size() == sizeof(ckpt) + ckpt.data_tgt.capacity() +
                ckpt.data_dft.capacity() + ckpt.data_spec.capacity() +
                ckpt.layout_tgt.capacity() + ckpt.layout_dft.capacity());

        ckpt.clear();
        assert(ckpt.n_tokens == 0);
        assert(ckpt.pos_min == -1);
        assert(ckpt.pos_max == -1);
        assert(ckpt.empty());
        assert(ckpt.data_tgt.empty() && ckpt.data_dft.empty() && ckpt.data_spec.empty());
    }

    {
        server_prompt prompt = make_prompt({1, 2, 3});
        prompt.checkpoints.push_back(make_checkpoint(3, 3, 16));

        const server_prompt clone = prompt.clone();
        assert(clone.n_tokens() == 3);
        assert(clone.checkpoints.size() == 1);
        assert(clone.checkpoints.front().get() == prompt.checkpoints.front().get());

        server_prompt_cache_state state;
        state.prompt = std::move(prompt);
        state.data.main.resize(64);
        state.data.drft.resize(32);
        const auto & ckpt_ptr = state.prompt.checkpoints.front();
        assert(state.accounted_size() == 96 + sizeof(common_prompt_checkpoint) +
                ckpt_ptr->data_tgt.capacity() + ckpt_ptr->data_dft.capacity() +
                ckpt_ptr->layout_tgt.capacity() + ckpt_ptr->layout_dft.capacity() +
                2*sizeof(void *));
    }

    return 0;
}
