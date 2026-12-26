// TODO: merge with test-recurrent-state-rollback.cpp
// TODO: merge with test-state-restore-fragmented.cpp

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "speculative.h"
#include "../src/llama-memory.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-io.h"
#include "ggml-backend.h"
#include "../src/llama-model.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <atomic>
#include <clocale>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <functional>
#include <iterator>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

constexpr double NMSE_THRESHOLD = 1e-5;

enum class test_status {
    PASS,
    FAIL,
    SKIP,
};

static const char * test_status_str(test_status status) {
    switch (status) {
        case test_status::PASS: return "\033[1;32mPASS\033[0m";
        case test_status::FAIL: return "\033[1;31mFAIL\033[0m";
        case test_status::SKIP: return "\033[1;33mSKIP\033[0m";
    }
    return "";
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        const float a_i = a[i];
        const float b_i = b[i];

        mse_a_b += (double) (a_i - b_i) * (a_i - b_i);
        mse_a_0 += (double) a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct generation_result {
    llama_tokens tokens;
    std::vector<std::vector<float>> logits;

    bool empty() const { return tokens.empty(); }
};

static bool get_current_logits(llama_context * ctx, std::vector<float> & out) {
    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        return false;
    }
    out.assign(logits, logits + n_vocab);
    return true;
}

static generation_result generate_tokens(llama_context * ctx, llama_sampler * smpl, int & n_past, int32_t n_predict, llama_seq_id seq_id) {
    generation_result result;
    common_batch batch(ctx);

    for (int i = 0; i < n_predict; i++) {
        std::vector<float> logits;
        if (!get_current_logits(ctx, logits)) {
            LOG_ERR("\n%s: failed to get logits\n", __func__);
            return {};
        }

        auto next_token = llama_sampler_sample(smpl, ctx, -1);

        // LOG_LEVEL_INFO gate: visible in single-model mode, silenced in --models table mode
        LOGV(LOG_LEVEL_INFO, "%d ", next_token);
        result.tokens.push_back(next_token);
        result.logits.push_back(std::move(logits));

        batch.clear();
        batch.add(next_token, n_past, seq_id, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("\n%s: failed to evaluate\n", __func__);
            return {};
        }
        n_past++;
    }

    return result;
}

static bool generate_tokens_compare(
        llama_context * ctx, llama_sampler * smpl, int & n_past, int32_t n_predict, llama_seq_id seq_id,
        const generation_result & expected) {
    if (expected.tokens.size() != expected.logits.size() || expected.tokens.size() < (size_t) n_predict) {
        LOG_ERR("\n%s: invalid expected generation\n", __func__);
        return false;
    }

    common_batch batch(ctx);

    for (int i = 0; i < n_predict; i++) {
        std::vector<float> logits;
        if (!get_current_logits(ctx, logits)) {
            LOG_ERR("\n%s: failed to get logits\n", __func__);
            return false;
        }
        if (logits.size() != expected.logits[i].size()) {
            LOG_ERR("\n%s: logits size mismatch at step %d: %zu != %zu\n", __func__, i, logits.size(), expected.logits[i].size());
            return false;
        }

        const double nmse_val = nmse(expected.logits[i], logits);
        LOG_TRC("%s: step %d nmse = %.6e\n", __func__, i, nmse_val);
        if (nmse_val > NMSE_THRESHOLD) {
            LOG_ERR("\n%s: error: NMSE at step %d is %.6e (threshold %.1e)\n", __func__, i, nmse_val, NMSE_THRESHOLD);
            return false;
        }

        const auto next_token = llama_sampler_sample(smpl, ctx, -1);
        const auto expected_token = expected.tokens[i];

        LOGV(LOG_LEVEL_INFO, "%d ", next_token);
        if (next_token != expected_token) {
            LOG_TRC("%s: sampled token %d differs from expected %d, using expected token\n", __func__, next_token, expected_token);
        }

        batch.clear();
        batch.add(expected_token, n_past, seq_id, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("\n%s: failed to evaluate\n", __func__);
            return false;
        }
        n_past++;
    }

    return true;
}

static bool test_tail_state_contract(
        llama_model * model, const common_params & params, const llama_tokens & tokens) {
    if (params.kv_tail_tokens.empty() ||
            !std::all_of(params.kv_tail_tokens.begin(), params.kv_tail_tokens.end(), ::isdigit) ||
            std::stoul(params.kv_tail_tokens) == 0) {
        return true;
    }

    auto source_params = common_context_params_to_llama(params);
    auto source = llama_context_ptr{llama_init_from_model(model, source_params)};
    if (!source) {
        LOG_ERR("%s: failed to create source context\n", __func__);
        return false;
    }
    int n_past = 0;
    if (!common_prompt_batch_decode(source.get(), tokens, int(tokens.size()), n_past,
            params.n_batch, {}, false)) {
        return false;
    }

    const size_t exact_size = llama_state_get_size(source.get());
    std::vector<uint8_t> exact(exact_size);
    if (llama_state_get_data(source.get(), exact.data(), exact.size()) != exact.size()) {
        LOG_ERR("%s: exact full-state size/write mismatch\n", __func__);
        return false;
    }

    llama_kv_tail_coverage_info coverage_before{};
    if (!llama_kv_tail_get_coverage(source.get(), 0, 0, &coverage_before)) {
        LOG_ERR("%s: failed to query initial tail coverage\n", __func__);
        return false;
    }

    const auto body_flag = llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_BODY_ONLY);
    const size_t body_size = llama_state_get_size_ext(source.get(), body_flag);
    const bool has_overlay_state = exact_size > body_size;

    if (params.kvarn.type == LLAMA_KVARN_TYPE_DISABLED && has_overlay_state) {
        const bool needs_partial =
                llama_get_memory(source.get())->requires_state_for_partial_restore();
        const auto partial_flag = llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const auto exact_flag = llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED);
        const size_t partial_size = llama_state_seq_get_size_ext(source.get(), 0, partial_flag);
        const size_t self_contained_size = llama_state_seq_get_size_ext(source.get(), 0, exact_flag);
        if (needs_partial) {
            if (partial_size == 0 || partial_size >= self_contained_size) {
                LOG_ERR("%s: standard precision-tail partial checkpoint copied the body (%zu >= %zu)\n",
                        __func__, partial_size, self_contained_size);
                return false;
            }
        } else if (self_contained_size > 0 && partial_size >= self_contained_size) {
            LOG_ERR("%s: overlay-with-body partial checkpoint copied the body (%zu >= %zu)\n",
                    __func__, partial_size, self_contained_size);
            return false;
        }
    }

    if (has_overlay_state) {
        auto mismatch_params = source_params;
        mismatch_params.kv_tail_tokens++;
        auto mismatch = llama_context_ptr{llama_init_from_model(model, mismatch_params)};
        if (!mismatch) {
            LOG_ERR("%s: failed to create mismatch context\n", __func__);
            return false;
        }
        if (llama_state_set_data(mismatch.get(), exact.data(), exact.size()) != 0) {
            LOG_ERR("%s: mismatched overlay tail configuration was accepted\n", __func__);
            return false;
        }
    }

    std::vector<uint8_t> body(body_size);
    if (llama_state_get_data_ext(source.get(), body.data(), body.size(), body_flag) != body.size()) {
        LOG_ERR("%s: body-only full-state size/write mismatch\n", __func__);
        return false;
    }
    llama_memory_clear(llama_get_memory(source.get()), true);
    if (llama_state_set_data(source.get(), body.data(), body.size()) != body.size()) {
        LOG_ERR("%s: body-only full state could not be restored\n", __func__);
        return false;
    }

    llama_kv_tail_coverage_info coverage_after{};
    if (!llama_kv_tail_get_coverage(source.get(), 0, 0, &coverage_after)) {
        LOG_ERR("%s: failed to query restored tail coverage\n", __func__);
        return false;
    }
    llama_kv_tail_coverage_aggregate aggregate{};
    if (!llama_kv_tail_get_coverage_aggregate(source.get(), 0, &aggregate) || aggregate.groups == 0) {
        LOG_ERR("%s: failed to query aggregate restored coverage\n", __func__);
        return false;
    }
    if (has_overlay_state) {
        if (coverage_after.exact != 0 ||
                (coverage_after.degradation_flags & LLAMA_KV_TAIL_DEGRADED_BODY_ONLY_STATE) == 0 ||
                aggregate.exact != 0 || aggregate.none_groups != aggregate.groups ||
                (aggregate.degradation_flags & LLAMA_KV_TAIL_DEGRADED_BODY_ONLY_STATE) == 0) {
            LOG_ERR("%s: overlay body-only restore did not expose degraded coverage\n", __func__);
            return false;
        }
    } else if (coverage_after.state != coverage_before.state ||
            coverage_after.requested != coverage_before.requested ||
            coverage_after.exact != coverage_before.exact || coverage_after.degradation_flags != 0 ||
            aggregate.degradation_flags != 0) {
        LOG_ERR("%s: native-exact body state did not preserve exact coverage\n", __func__);
        return false;
    }
    LOG("\nPASS: representation-specific full and body-only tail state\n");
    return true;
}

static bool test_cross_ubatch_tail_state(
        llama_model * model, const common_params & params, const llama_tokens & tokens,
        uint32_t source_ubatch, uint32_t destination_ubatch) {
    if (params.kv_tail_tokens.empty() ||
            !std::all_of(params.kv_tail_tokens.begin(), params.kv_tail_tokens.end(), ::isdigit) ||
            std::stoul(params.kv_tail_tokens) == 0) {
        return true;
    }

    auto source_params = common_context_params_to_llama(params);
    source_params.n_ubatch = source_ubatch;
    source_params.n_batch = std::max<uint32_t>(source_params.n_batch, source_ubatch);
    auto destination_params = source_params;
    destination_params.n_ubatch = destination_ubatch;
    destination_params.n_batch = std::max<uint32_t>(destination_params.n_batch, destination_ubatch);

    auto source = llama_context_ptr{llama_init_from_model(model, source_params)};
    auto destination = llama_context_ptr{llama_init_from_model(model, destination_params)};
    if (!source || !destination) {
        LOG_ERR("%s: failed to create ubatch %u -> %u contexts\n",
                __func__, source_ubatch, destination_ubatch);
        return false;
    }

    int n_past = 0;
    if (!common_prompt_batch_decode(source.get(), tokens, int(tokens.size()), n_past,
            source_params.n_batch, {}, false)) {
        return false;
    }

    std::vector<uint8_t> state(llama_state_get_size(source.get()));
    if (llama_state_get_data(source.get(), state.data(), state.size()) != state.size() ||
            llama_state_set_data(destination.get(), state.data(), state.size()) != state.size()) {
        LOG_ERR("%s: full-state transfer failed for ubatch %u -> %u\n",
                __func__, source_ubatch, destination_ubatch);
        return false;
    }

    const llama_token probe = tokens.empty() ? 1 : tokens.back();
    common_batch source_batch(source.get());
    common_batch destination_batch(destination.get());
    source_batch.add(probe, n_past, 0, true);
    destination_batch.add(probe, n_past, 0, true);
    if (llama_process(source.get(), LLAMA_PROCESS_TYPE_DECODE, source_batch.get()) ||
            llama_process(destination.get(), LLAMA_PROCESS_TYPE_DECODE, destination_batch.get())) {
        LOG_ERR("%s: probe decode failed for ubatch %u -> %u\n",
                __func__, source_ubatch, destination_ubatch);
        return false;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * expected = llama_get_logits_ith(source.get(), -1);
    const float * actual = llama_get_logits_ith(destination.get(), -1);
    double squared_error = 0.0;
    double squared_reference = 0.0;
    double max_abs_error = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double diff = double(expected[i]) - double(actual[i]);
        squared_error += diff*diff;
        squared_reference += double(expected[i])*double(expected[i]);
        max_abs_error = std::max(max_abs_error, std::fabs(diff));
    }
    const double nmse = squared_error/std::max(squared_reference, 1e-30);
    if (!std::isfinite(nmse) || nmse > 1e-10 || max_abs_error > 1e-4) {
        LOG_ERR("%s: logits changed for ubatch %u -> %u (nmse=%g max_abs=%g)\n",
                __func__, source_ubatch, destination_ubatch, nmse, max_abs_error);
        return false;
    }

    LOG("\nPASS: logical tail state ubatch %u -> %u\n", source_ubatch, destination_ubatch);
    return true;
}

static bool test_tail_copy_is_immediately_saveable(
        llama_model * model, const common_params & params, const llama_tokens & tokens, bool unified) {
    if (params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED || params.kv_tail_tokens.empty() ||
            !std::all_of(params.kv_tail_tokens.begin(), params.kv_tail_tokens.end(), ::isdigit) ||
            std::stoul(params.kv_tail_tokens) == 0) {
        return true;
    }

    auto context_params = common_context_params_to_llama(params);
    context_params.n_seq_max = 3;
    context_params.kv_unified = unified;
    auto source = llama_context_ptr{llama_init_from_model(model, context_params)};
    auto restored = llama_context_ptr{llama_init_from_model(model, context_params)};
    if (!source || !restored) {
        LOG_ERR("%s: failed to create sequence-copy contexts\n", __func__);
        return false;
    }
    if (!unified && std::stoul(params.kv_tail_tokens) >= llama_n_ctx_seq(source.get())) {
        // A tail that covers the complete rounded per-sequence window is
        // promoted to native exact storage and has no overlay frame to copy.
        return true;
    }

    int n_past = 0;
    if (!common_prompt_batch_decode(source.get(), tokens, int(tokens.size()), n_past,
            context_params.n_batch, {}, false)) {
        return false;
    }
    llama_memory_t memory = llama_get_memory(source.get());
    llama_memory_seq_cp(memory, 0, 1, 0, -1);
    if (llama_memory_seq_pos_max(memory, 1) != llama_memory_seq_pos_max(memory, 0)) {
        LOG_ERR("%s: copied body positions were not immediately observable\n", __func__);
        return false;
    }
    llama_kv_tail_coverage_info source_coverage{};
    llama_kv_tail_coverage_info pending_coverage{};
    if (!llama_kv_tail_get_coverage(source.get(), 0, 0, &source_coverage) ||
            !llama_kv_tail_get_coverage(source.get(), 1, 0, &pending_coverage) ||
            source_coverage.requested != pending_coverage.requested ||
            source_coverage.exact != pending_coverage.exact) {
        LOG_ERR("%s: pending exact coverage did not describe the logical copy "
                "(source requested=%u exact=%u flags=%u, destination requested=%u exact=%u flags=%u)\n",
                __func__, source_coverage.requested, source_coverage.exact, source_coverage.degradation_flags,
                pending_coverage.requested, pending_coverage.exact, pending_coverage.degradation_flags);
        LOG_ERR("%s: body positions source=%d destination=%d\n", __func__,
                llama_memory_seq_pos_max(memory, 0), llama_memory_seq_pos_max(memory, 1));
        return false;
    }
    llama_memory_seq_cp(memory, 0, 2, 0, -1);

    const size_t state_size = llama_state_seq_get_size(source.get(), 1);
    if (state_size == 0 || state_size != llama_state_seq_get_size(source.get(), 1)) {
        LOG_ERR("%s: pending sequence state sizing was unstable\n", __func__);
        return false;
    }
    std::vector<uint8_t> state(state_size);
    if (llama_state_seq_get_data(source.get(), state.data(), state.size(), 1) != state.size() ||
            llama_state_seq_set_data(restored.get(), state.data(), state.size(), 1) != state.size()) {
        LOG_ERR("%s: immediate copied-sequence save/restore failed\n", __func__);
        return false;
    }

    auto corruption_guard = llama_context_ptr{llama_init_from_model(model, context_params)};
    if (!corruption_guard ||
            llama_state_seq_set_data(corruption_guard.get(), state.data(), state.size(), 1) != state.size()) {
        LOG_ERR("%s: failed to initialize corrupt-state destination guard\n", __func__);
        return false;
    }
    auto read_u32 = [&](const std::vector<uint8_t> & bytes, size_t offset) {
        uint32_t value;
        if (offset > bytes.size() || bytes.size() - offset < sizeof(value)) {
            throw std::runtime_error("state parser exceeded the buffer");
        }
        std::memcpy(&value, bytes.data() + offset, sizeof(value));
        return value;
    };
    auto write_u32 = [&](std::vector<uint8_t> & bytes, size_t offset, uint32_t value) {
        if (offset > bytes.size() || bytes.size() - offset < sizeof(value)) {
            throw std::runtime_error("state mutator exceeded the buffer");
        }
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    };
    const uint32_t tail_magic = 0x4c54564b;
    size_t frame = std::string::npos;
    for (size_t i = 0; i + sizeof(tail_magic) <= state.size(); ++i) {
        if (read_u32(state, i) == tail_magic) {
            frame = i;
            break;
        }
    }
    if (frame == std::string::npos || read_u32(state, frame + 4) != 5) {
        LOG_ERR("%s: could not locate standard tail state v5 frame\n", __func__);
        return false;
    }
    const uint32_t group_size = read_u32(state, frame + 28);
    const size_t manifest = frame + 32 + group_size + 3*sizeof(uint64_t);
    const uint32_t stream_count = read_u32(state, manifest);
    const uint32_t n_pos_per_embd = read_u32(state, manifest + 8);
    const uint32_t saved_n_seq_max = read_u32(state, manifest + 12);
    const uint32_t body_layer_count = read_u32(state, manifest + 16);
    size_t cursor = manifest + 20 + size_t(body_layer_count)*36;
    std::vector<uint32_t> body_cell_counts;
    for (uint32_t s = 0; s < stream_count; ++s) {
        const uint32_t cell_count = read_u32(state, cursor);
        const uint32_t run_count = read_u32(state, cursor + 4);
        body_cell_counts.push_back(cell_count);
        cursor += 8 + size_t(run_count)*sizeof(uint32_t);
        for (uint32_t i = 0; i < cell_count; ++i) {
            cursor += sizeof(uint32_t) + sizeof(uint64_t); // source cell + generation
            cursor += sizeof(llama_pos);
            if (n_pos_per_embd > 1) {
                cursor += sizeof(llama_pos)*2;
            }
            const uint32_t seq_count = read_u32(state, cursor);
            cursor += sizeof(uint32_t) + size_t(seq_count)*sizeof(llama_seq_id);
        }
    }
    const size_t tail_header = cursor;
    const uint32_t record_count = read_u32(state, tail_header + 8);
    const uint32_t payload_count = read_u32(state, tail_header + 12);
    const size_t record_begin = tail_header + 24;
    const size_t record_size = 40;
    const size_t tail_layer_begin = record_begin + size_t(record_count)*record_size;
    if (record_count < 2 || payload_count < 2 || body_cell_counts.empty()) {
        LOG_ERR("%s: tail state fixture did not contain enough records for corruption tests\n", __func__);
        return false;
    }

    const llama_pos guard_pos = llama_memory_seq_pos_max(llama_get_memory(corruption_guard.get()), 1);
    auto expect_rejected = [&](std::vector<uint8_t> corrupt, size_t supplied_size, const char * name) {
        if (llama_state_seq_set_data(corruption_guard.get(), corrupt.data(), supplied_size, 1) != 0) {
            LOG_ERR("%s: corrupt state case '%s' was accepted\n", __func__, name);
            return false;
        }
        if (llama_memory_seq_pos_max(llama_get_memory(corruption_guard.get()), 1) != guard_pos) {
            LOG_ERR("%s: corrupt state case '%s' changed the live destination\n", __func__, name);
            return false;
        }
        return true;
    };
    {
        auto corrupt = state;
        write_u32(corrupt, record_begin, saved_n_seq_max);
        if (!expect_rejected(std::move(corrupt), state.size(), "sequence ID")) return false;
    }
    {
        auto corrupt = state;
        write_u32(corrupt, record_begin + 4, stream_count);
        if (!expect_rejected(std::move(corrupt), state.size(), "stream")) return false;
    }
    {
        auto corrupt = state;
        const uint32_t record_stream = read_u32(corrupt, record_begin + 4);
        write_u32(corrupt, record_begin + 8, body_cell_counts.at(record_stream));
        if (!expect_rejected(std::move(corrupt), state.size(), "body ordinal")) return false;
    }
    {
        auto corrupt = state;
        write_u32(corrupt, record_begin + 32, payload_count);
        if (!expect_rejected(std::move(corrupt), state.size(), "payload ordinal")) return false;
    }
    {
        auto corrupt = state;
        write_u32(corrupt, record_begin + 36, UINT32_MAX);
        if (!expect_rejected(std::move(corrupt), state.size(), "tail ring slot")) return false;
    }
    {
        auto corrupt = state;
        std::memcpy(corrupt.data() + record_begin + record_size,
                corrupt.data() + record_begin, 3*sizeof(uint32_t));
        if (!expect_rejected(std::move(corrupt), state.size(), "duplicate identity")) return false;
    }
    {
        auto corrupt = state;
        write_u32(corrupt, record_begin + 32, 1);
        if (!expect_rejected(std::move(corrupt), state.size(), "unreferenced payload")) return false;
    }
    {
        auto corrupt = state;
        write_u32(corrupt, tail_layer_begin, read_u32(corrupt, tail_layer_begin) + 1);
        if (!expect_rejected(std::move(corrupt), state.size(), "layer ID")) return false;
    }
    {
        auto corrupt = state;
        write_u32(corrupt, tail_header + 12, UINT32_MAX);
        if (!expect_rejected(std::move(corrupt), state.size(), "slot exhaustion")) return false;
    }
    if (!expect_rejected(state, state.size() - 1, "truncated row")) {
        return false;
    }

    const llama_token probe = tokens.empty() ? 1 : tokens.back();
    common_batch source_batch(source.get());
    common_batch restored_batch(restored.get());
    common_batch guard_batch(corruption_guard.get());
    source_batch.add(probe, n_past, 0, true);
    restored_batch.add(probe, n_past, 1, true);
    guard_batch.add(probe, n_past, 1, true);
    if (llama_process(source.get(), LLAMA_PROCESS_TYPE_DECODE, source_batch.get()) || llama_process(restored.get(), LLAMA_PROCESS_TYPE_DECODE, restored_batch.get()) ||
            llama_process(corruption_guard.get(), LLAMA_PROCESS_TYPE_DECODE, guard_batch.get())) {
        LOG_ERR("%s: continuation decode failed\n", __func__);
        return false;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * expected = llama_get_logits_ith(source.get(), -1);
    const float * actual = llama_get_logits_ith(restored.get(), -1);
    const float * guarded = llama_get_logits_ith(corruption_guard.get(), -1);
    double restored_squared_error = 0.0;
    double guard_squared_error = 0.0;
    double squared_reference = 0.0;
    double restored_max_abs_error = 0.0;
    double guard_max_abs_error = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double diff = double(expected[i]) - double(actual[i]);
        const double guard_diff = double(expected[i]) - double(guarded[i]);
        restored_squared_error += diff*diff;
        guard_squared_error += guard_diff*guard_diff;
        squared_reference += double(expected[i])*double(expected[i]);
        restored_max_abs_error = std::max(restored_max_abs_error, std::fabs(diff));
        guard_max_abs_error = std::max(guard_max_abs_error, std::fabs(guard_diff));
    }
    const double denominator = std::max(squared_reference, 1e-30);
    const double restored_nmse = restored_squared_error/denominator;
    const double guard_nmse = guard_squared_error/denominator;
    if (!std::isfinite(restored_nmse) || restored_nmse > 1e-10 || restored_max_abs_error > 1e-4 ||
            !std::isfinite(guard_nmse) || guard_nmse > 1e-10 || guard_max_abs_error > 1e-4) {
        LOG_ERR("%s: immediate copied-sequence continuation changed logits "
                "(restored nmse=%g max_abs=%g, guard nmse=%g max_abs=%g)\n",
                __func__, restored_nmse, restored_max_abs_error, guard_nmse, guard_max_abs_error);
        return false;
    }
    LOG("\nPASS: standard tail copy is immediately saveable (%s)\n", unified ? "unified" : "non-unified");
    return true;
}

static bool test_kvarn_full_window_native_exact(
        llama_model * model, const common_params & params, const llama_tokens & tokens) {
    if (params.kvarn.type == LLAMA_KVARN_TYPE_DISABLED ||
            params.kv_tail_tokens.empty() ||
            !std::all_of(params.kv_tail_tokens.begin(), params.kv_tail_tokens.end(), ::isdigit)) {
        return true;
    }

    auto candidate_params = common_context_params_to_llama(params);
    if (candidate_params.n_ctx == 0 || candidate_params.kv_tail_tokens < candidate_params.n_ctx) {
        return true;
    }

    auto oracle_params = candidate_params;
    oracle_params.kvarn = llama_kvarn_default_params();
    oracle_params.type_k = candidate_params.kv_tail_type;
    oracle_params.type_v = candidate_params.kv_tail_type;
    oracle_params.kv_tail_tokens = 0;
    oracle_params.kv_tail_config = nullptr;

    auto candidate = llama_context_ptr{llama_init_from_model(model, candidate_params)};
    auto oracle = llama_context_ptr{llama_init_from_model(model, oracle_params)};
    if (!candidate || !oracle) {
        LOG_ERR("%s: failed to create promoted/oracle contexts\n", __func__);
        return false;
    }

    int candidate_past = 0;
    int oracle_past = 0;
    if (!common_prompt_batch_decode(candidate.get(), tokens, int(tokens.size()), candidate_past,
                candidate_params.n_batch, {}, false) ||
            !common_prompt_batch_decode(oracle.get(), tokens, int(tokens.size()), oracle_past,
                oracle_params.n_batch, {}, false)) {
        LOG_ERR("%s: failed to decode promoted/oracle prompts\n", __func__);
        return false;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * actual = llama_get_logits_ith(candidate.get(), -1);
    const float * expected = llama_get_logits_ith(oracle.get(), -1);
    double squared_error = 0.0;
    double squared_reference = 0.0;
    double max_abs_error = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double diff = double(actual[i]) - double(expected[i]);
        squared_error += diff*diff;
        squared_reference += double(expected[i])*double(expected[i]);
        max_abs_error = std::max(max_abs_error, std::fabs(diff));
    }
    const double nmse = squared_error/std::max(squared_reference, 1e-30);
    if (!std::isfinite(nmse) || nmse > 1e-10 || max_abs_error > 1e-4) {
        LOG_ERR("%s: promoted exact cache differs from direct %s cache (nmse=%g max_abs=%g)\n",
                __func__, ggml_type_name(candidate_params.kv_tail_type), nmse, max_abs_error);
        return false;
    }

    LOG("\nPASS: full-window KVarN promotion matches direct %s cache\n",
            ggml_type_name(candidate_params.kv_tail_type));
    return true;
}

static bool test_kvarn_partial_checkpoint_history(
        llama_model * model, const common_params & params, const llama_tokens & tokens,
        bool single_stream_only = false) {
    if (params.kvarn.type == LLAMA_KVARN_TYPE_DISABLED || params.kv_tail_tokens.empty() ||
            !std::all_of(params.kv_tail_tokens.begin(), params.kv_tail_tokens.end(), ::isdigit) ||
            std::stoul(params.kv_tail_tokens) == 0) {
        if (single_stream_only) {
            LOG_ERR("%s: targeted HYBRID partial checkpoint test requires KVarN and a nonzero numeric exact tail\n", __func__);
            return false;
        }
        return true;
    }

    auto context_params = common_context_params_to_llama(params);
    context_params.n_seq_max = 1;
    const uint32_t prefix_tokens = context_params.kv_tail_tokens + context_params.n_ubatch + 1;
    context_params.n_ctx = std::max(context_params.n_ctx, prefix_tokens + 16);
    auto context = llama_context_ptr{llama_init_from_model(model, context_params)};
    if (!context) {
        LOG_ERR("%s: failed to create KVarN checkpoint context\n", __func__);
        return false;
    }
    if (single_stream_only) {
        auto * hybrid = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(context.get()));
        if (!hybrid || !hybrid->requires_state_for_partial_restore() ||
                !hybrid->get_mem_attn_base()->requires_state_for_partial_restore()) {
            LOG_ERR("%s: targeted HYBRID partial checkpoint test requires hybrid memory with stateful attention-tail restoration\n", __func__);
            return false;
        }
    }

    llama_tokens prefix;
    prefix.reserve(prefix_tokens);
    for (uint32_t i = 0; i < prefix_tokens; ++i) {
        prefix.push_back(tokens.empty() ? llama_token(1) : tokens[i % tokens.size()]);
    }
    int n_past = 0;
    for (size_t offset = 0; offset < prefix.size();) {
        const int32_t count = int32_t(std::min<size_t>(context_params.n_batch, prefix.size() - offset));
        common_batch batch(context.get());
        for (int32_t i = 0; i < count; ++i) {
            batch.add(prefix[offset + i], n_past + i, 0 , false);
        }
        if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("%s: failed to decode wrapped-tail prefix chunk\n", __func__);
            return false;
        }
        offset += count;
        n_past += count;
    }

    if (single_stream_only) {
        LOG_INF("%s: targeted single-stream HYBRID mode skips the unrelated two-sequence on-device checkpoint subcase\n", __func__);
    } else {
        auto device_params = context_params;
        device_params.n_seq_max = 2;
        device_params.n_ctx = std::max(device_params.n_ctx, 2*(prefix_tokens + 16));
        auto device_context = llama_context_ptr{llama_init_from_model(model, device_params)};
        if (!device_context) {
            LOG_ERR("%s: failed to create wrapped on-device checkpoint context\n", __func__);
            return false;
        }

        int device_past = 0;
        for (size_t offset = 0; offset < prefix.size();) {
            const int32_t count = int32_t(std::min<size_t>(device_params.n_batch, prefix.size() - offset));
            common_batch batch(device_context.get());
            for (int32_t i = 0; i < count; ++i) {
                batch.add(prefix[offset + i], device_past + i, 0 , false);
            }
            if (llama_process(device_context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("%s: failed to decode wrapped on-device prefix chunk\n", __func__);
                return false;
            }
            offset += count;
            device_past += count;
        }

        const auto device_flags = llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
        std::vector<uint8_t> device_state(llama_state_seq_get_size_ext(
                device_context.get(), 0, device_flags));
        if (device_state.empty() || llama_state_seq_get_data_ext(
                device_context.get(), device_state.data(), device_state.size(), 0, device_flags) != device_state.size()) {
            LOG_ERR("%s: failed to save wrapped on-device checkpoint\n", __func__);
            return false;
        }

        const llama_token device_probe = tokens.empty() ? llama_token(2) : tokens.front();
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        common_batch source_probe(device_context.get());
        source_probe.add(device_probe, device_past, 0 , true);
        if (llama_process(device_context.get(), LLAMA_PROCESS_TYPE_DECODE, source_probe.get())) {
            LOG_ERR("%s: failed to decode wrapped on-device source probe\n", __func__);
            return false;
        }
        const float * source_values = llama_get_logits_ith(device_context.get(), -1);
        std::vector<float> source_logits(source_values, source_values + n_vocab);

        llama_memory_clear(llama_get_memory(device_context.get()), true);
        if (llama_state_seq_set_data_ext(
                device_context.get(), device_state.data(), device_state.size(), 1, device_flags) != device_state.size()) {
            LOG_ERR("%s: failed to restore wrapped on-device checkpoint\n", __func__);
            return false;
        }
        common_batch destination_probe(device_context.get());
        destination_probe.add(device_probe, device_past, 1 , true);
        if (llama_process(device_context.get(), LLAMA_PROCESS_TYPE_DECODE, destination_probe.get())) {
            LOG_ERR("%s: failed to decode wrapped on-device destination probe\n", __func__);
            return false;
        }
        const float * destination_logits = llama_get_logits_ith(device_context.get(), -1);
        double squared_error = 0.0;
        double squared_reference = 0.0;
        double max_abs_error = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const double diff = double(source_logits[i]) - double(destination_logits[i]);
            squared_error += diff*diff;
            squared_reference += double(source_logits[i])*double(source_logits[i]);
            max_abs_error = std::max(max_abs_error, std::fabs(diff));
        }
        const double nmse = squared_error/std::max(squared_reference, 1e-30);
        if (!std::isfinite(nmse) || nmse > 1e-10 || max_abs_error > 1e-4) {
            LOG_ERR("%s: wrapped on-device continuation changed (nmse=%g max_abs=%g)\n",
                    __func__, nmse, max_abs_error);
            return false;
        }
    }

    const auto partial_flags = llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    const auto self_flags = llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED);
    std::vector<double> save_times_ms;
    std::vector<double> restore_times_ms;
    const auto save_partial = [&](std::vector<uint8_t> & state) {
        const auto start = std::chrono::steady_clock::now();
        state.resize(llama_state_seq_get_size_ext(context.get(), 0, partial_flags));
        const bool result = !state.empty() && llama_state_seq_get_data_ext(
                context.get(), state.data(), state.size(), 0, partial_flags) == state.size();
        save_times_ms.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
        return result;
    };
    const auto restore_partial = [&](const std::vector<uint8_t> & state) {
        const auto start = std::chrono::steady_clock::now();
        const bool result = llama_state_seq_set_data_ext(
                context.get(), state.data(), state.size(), 0, partial_flags) == state.size();
        restore_times_ms.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
        return result;
    };
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto decode_probe = [&](llama_token token, int position, std::vector<float> & logits) {
        common_batch batch(context.get());
        batch.add(token, position, 0 , true);
        if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            return false;
        }
        const float * values = llama_get_logits_ith(context.get(), -1);
        logits.assign(values, values + n_vocab);
        return true;
    };
    const auto logits_match = [&](const std::vector<float> & expected, const std::vector<float> & actual) {
        double squared_error = 0.0;
        double squared_reference = 0.0;
        double max_abs_error = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const double diff = double(expected[i]) - double(actual[i]);
            squared_error += diff*diff;
            squared_reference += double(expected[i])*double(expected[i]);
            max_abs_error = std::max(max_abs_error, std::fabs(diff));
        }
        const double nmse = squared_error/std::max(squared_reference, 1e-30);
        return std::isfinite(nmse) && nmse <= 1e-10 && max_abs_error <= 1e-4;
    };
    const llama_token probe_a = tokens.empty() ? llama_token(2) : tokens.front();
    const llama_token probe_b = tokens.size() < 2 ? llama_token(3) : tokens[1];
    const llama_token extension = tokens.size() < 3 ? llama_token(4) : tokens[2];

    const uint64_t checkpoint_owner_id = llama_kvarn_state_owner_id(context.get());
    const uint64_t checkpoint_owner_epoch = llama_kvarn_state_owner_epoch(context.get());
    if (checkpoint_owner_id == 0 || checkpoint_owner_epoch == 0 || checkpoint_owner_epoch == UINT64_MAX) {
        LOG_ERR("%s: checkpoint fixture has no valid KVarN owner lineage\n", __func__);
        return false;
    }
    std::vector<uint8_t> checkpoint_a;
    if (!save_partial(checkpoint_a)) {
        LOG_ERR("%s: failed to save checkpoint A\n", __func__);
        return false;
    }
    std::vector<float> oracle_a;
    if (!decode_probe(probe_a, n_past, oracle_a) || !restore_partial(checkpoint_a)) {
        LOG_ERR("%s: failed to establish checkpoint A oracle\n", __func__);
        return false;
    }

    common_batch extension_batch(context.get());
    for (int i = 0; i < 3; ++i) {
        extension_batch.add(extension, n_past + i, 0 , i == 2);
    }
    if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, extension_batch.get())) {
        LOG_ERR("%s: failed to advance from checkpoint A to B\n", __func__);
        return false;
    }
    const int checkpoint_b_past = n_past + 3;
    std::vector<uint8_t> checkpoint_b;
    if (!save_partial(checkpoint_b)) {
        LOG_ERR("%s: failed to save checkpoint B\n", __func__);
        return false;
    }
    std::vector<float> oracle_b;
    if (!decode_probe(probe_b, checkpoint_b_past, oracle_b) || !restore_partial(checkpoint_b)) {
        LOG_ERR("%s: failed to establish checkpoint B oracle\n", __func__);
        return false;
    }
    if (const char * path = std::getenv("KVARN_TEST_EXPORT_SELF_STATE")) {
        std::vector<uint8_t> checkpoint_b_self(llama_state_seq_get_size_ext(context.get(), 0, self_flags));
        if (checkpoint_b_self.empty() || llama_state_seq_get_data_ext(
                context.get(), checkpoint_b_self.data(), checkpoint_b_self.size(), 0, self_flags) != checkpoint_b_self.size()) {
            LOG_ERR("%s: failed to capture self-contained compatibility fixture\n", __func__);
            return false;
        }
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char *>(checkpoint_b_self.data()), checkpoint_b_self.size());
        if (!output) {
            LOG_ERR("%s: failed to export self-contained compatibility fixture '%s'\n", __func__, path);
            return false;
        }
    }

    common_batch mutation_batch(context.get());
    mutation_batch.add(extension, checkpoint_b_past, 0 , false);
    mutation_batch.add(extension, checkpoint_b_past + 1, 0 , true);
    if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, mutation_batch.get())) {
        LOG_ERR("%s: failed to mutate live checkpoint state\n", __func__);
        return false;
    }
    const int live_past = checkpoint_b_past + 2;
    std::vector<uint8_t> live_state;
    if (!save_partial(live_state)) {
        LOG_ERR("%s: failed to save live corruption guard\n", __func__);
        return false;
    }
    std::vector<float> live_oracle;
    if (!decode_probe(probe_a, live_past, live_oracle) || !restore_partial(live_state)) {
        LOG_ERR("%s: failed to establish live corruption oracle\n", __func__);
        return false;
    }

    if (llama_kvarn_state_owner_id(context.get()) != checkpoint_owner_id ||
            llama_kvarn_state_owner_epoch(context.get()) != checkpoint_owner_epoch) {
        LOG_ERR("%s: live anchor no longer belongs to the saved checkpoint fixture\n", __func__);
        return false;
    }
    std::vector<uint8_t> live_self(llama_state_seq_get_size_ext(context.get(), 0, self_flags));
    if (live_self.empty() || llama_state_seq_get_data_ext(
                context.get(), live_self.data(), live_self.size(), 0, self_flags) != live_self.size()) {
        LOG_ERR("%s: failed to save self-contained restore anchor\n", __func__);
        return false;
    }
    const auto restore_live_anchor = [&]() {
        if (llama_state_seq_set_data_ext(
                    context.get(), live_self.data(), live_self.size(), 0, self_flags) != live_self.size()) {
            return false;
        }
        // This exact FULL anchor and checkpoints A/B were captured from the
        // same fixture lineage. FULL advances the live epoch; reconnect only
        // their saved owner/epoch, as SLOT_RESTORE does for a validated durable
        // companion. Partial replay still validates every cell reference.
        return llama_kvarn_adopt_state_owner_id(context.get(), checkpoint_owner_id) &&
               llama_kvarn_adopt_state_owner_epoch(context.get(), checkpoint_owner_epoch) &&
               llama_kvarn_state_owner_id(context.get()) == checkpoint_owner_id &&
               llama_kvarn_state_owner_epoch(context.get()) == checkpoint_owner_epoch;
    };
    std::unique_ptr<llama_state_seq_restore_plan, decltype(&llama_state_seq_restore_plan_free)> prepared(
            llama_state_seq_prepare_data_ext(
                    context.get(), checkpoint_b.data(), checkpoint_b.size(), 0, partial_flags),
            llama_state_seq_restore_plan_free);
    if (!prepared || llama_memory_seq_pos_max(llama_get_memory(context.get()), 0) != live_past - 1) {
        LOG_ERR("%s: prepared restore mutated the live destination\n", __func__);
        return false;
    }
    if (llama_state_seq_restore_plan_commit(prepared.get()) != checkpoint_b.size() ||
            llama_memory_seq_pos_max(llama_get_memory(context.get()), 0) != checkpoint_b_past - 1 ||
            !restore_live_anchor()) {
        LOG_ERR("%s: prepared restore commit or anchor recovery failed\n", __func__);
        return false;
    }

    const uint32_t kvarn_magic = 0x4e52564b;
    size_t kvarn_frame = std::string::npos;
    for (size_t i = 0; i + 2*sizeof(uint32_t) <= checkpoint_b.size(); ++i) {
        uint32_t value;
        std::memcpy(&value, checkpoint_b.data() + i, sizeof(value));
        if (value == kvarn_magic) {
            kvarn_frame = i;
            break;
        }
    }
    uint32_t version = 0;
    if (kvarn_frame != std::string::npos) {
        std::memcpy(&version, checkpoint_b.data() + kvarn_frame + sizeof(uint32_t), sizeof(version));
    }
    if (kvarn_frame == std::string::npos || version != 16) {
        LOG_ERR("%s: expected KVarN partial checkpoint format v16, found v%u\n", __func__, version);
        return false;
    }

    auto corrupt = checkpoint_b;
    const uint32_t unsupported_version = 17;
    std::memcpy(corrupt.data() + kvarn_frame + sizeof(uint32_t), &unsupported_version, sizeof(unsupported_version));
    std::unique_ptr<llama_state_seq_restore_plan, decltype(&llama_state_seq_restore_plan_free)> corrupt_plan(
            llama_state_seq_prepare_data_ext(
                    context.get(), corrupt.data(), corrupt.size(), 0, partial_flags),
            llama_state_seq_restore_plan_free);
    if (corrupt_plan) {
        LOG_ERR("%s: corrupt KVarN v16 frame produced a restore plan\n", __func__);
        return false;
    }
    if (llama_state_seq_set_data_ext(
            context.get(), corrupt.data(), corrupt.size(), 0, partial_flags) != 0) {
        LOG_ERR("%s: corrupt KVarN v15 frame was accepted\n", __func__);
        return false;
    }
    if (llama_memory_seq_pos_max(llama_get_memory(context.get()), 0) != live_past - 1) {
        LOG_ERR("%s: rejected KVarN frame changed live metadata\n", __func__);
        return false;
    }
    std::vector<float> live_after_reject;
    if (!decode_probe(probe_a, live_past, live_after_reject) ||
            !logits_match(live_oracle, live_after_reject)) {
        LOG_ERR("%s: rejected KVarN frame changed live tensor state\n", __func__);
        return false;
    }

    if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(context.get()))) {
        // Older dense hybrid checkpoints contained only the recurrent frame.
        // Produce that real legacy layout with the authoritative RS writer;
        // an exact-tail context must reject it without changing live state.
        struct legacy_writer final : llama_io_write_i {
            std::vector<uint8_t> bytes;
            void write(const void * data, size_t size) override {
                const auto * begin = static_cast<const uint8_t *>(data);
                bytes.insert(bytes.end(), begin, begin + size);
            }
            void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                const size_t begin = bytes.size();
                bytes.resize(begin + size);
                ggml_backend_tensor_get(tensor, bytes.data() + begin, offset, size);
            }
            size_t n_bytes() override { return bytes.size(); }
        } legacy;
        legacy.write(checkpoint_a.data(), sizeof(uint32_t) + sizeof(llama_seq_id));
        hybrid->get_mem_recr()->state_write(legacy, 0, partial_flags);
        std::vector<uint8_t> before_legacy, after_legacy;
        if (!save_partial(before_legacy)) {
            return false;
        }
        std::unique_ptr<llama_state_seq_restore_plan, decltype(&llama_state_seq_restore_plan_free)> legacy_plan(
                llama_state_seq_prepare_data_ext(
                        context.get(), legacy.bytes.data(), legacy.bytes.size(), 0, partial_flags),
                llama_state_seq_restore_plan_free);
        if (legacy_plan || llama_state_seq_set_data_ext(
                    context.get(), legacy.bytes.data(), legacy.bytes.size(), 0, partial_flags) != 0 ||
                !save_partial(after_legacy) || before_legacy != after_legacy) {
            LOG_ERR("%s: legacy RS-only checkpoint accepted or changed the live exact-tail state\n", __func__);
            return false;
        }
    }

    if (const char * path = std::getenv("KVARN_TEST_SELF_STATE")) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        std::streamsize size = input ? static_cast<std::streamsize>(input.tellg()) : -1;
        if (size <= 0) {
            LOG_ERR("%s: failed to open self-contained compatibility fixture '%s'\n", __func__, path);
            return false;
        }
        input.seekg(0);
        std::vector<uint8_t> state(static_cast<size_t>(size));
        input.read(reinterpret_cast<char *>(state.data()), size);
        std::vector<float> restored;
        if (!input || llama_state_seq_set_data_ext(
                    context.get(), state.data(), state.size(), 0, self_flags) != state.size() ||
                !decode_probe(probe_b, checkpoint_b_past, restored) || !logits_match(oracle_b, restored)) {
            LOG_ERR("%s: self-contained compatibility fixture continuation changed\n", __func__);
            return false;
        }
        LOG("\nPASS: self-contained KVarN compatibility fixture restored with matching continuation.\n");
    }

    if (const char * path = std::getenv("KVARN_TEST_V12_STATE")) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        std::streamsize size = -1;
        if (input) {
            size = static_cast<std::streamsize>(input.tellg());
        }
        if (size <= 0) {
            LOG_ERR("%s: failed to open v12 compatibility fixture '%s'\n", __func__, path);
            return false;
        }
        input.seekg(0);
        std::vector<uint8_t> v12_state(static_cast<size_t>(size));
        input.read(reinterpret_cast<char *>(v12_state.data()), size);
        std::vector<float> restored_v12;
        if (!input || !restore_partial(v12_state) ||
                !decode_probe(probe_b, checkpoint_b_past, restored_v12) ||
                !logits_match(oracle_b, restored_v12)) {
            LOG_ERR("%s: v12 partial checkpoint continuation changed\n", __func__);
            return false;
        }

        auto mismatch_params = context_params;
        ++mismatch_params.kv_tail_tokens;
        auto mismatch = llama_context_ptr{llama_init_from_model(model, mismatch_params)};
        if (!mismatch || llama_state_seq_set_data_ext(
                mismatch.get(), v12_state.data(), v12_state.size(), 0, partial_flags) != 0) {
            LOG_ERR("%s: mismatched KVarN context accepted the v12 checkpoint\n", __func__);
            return false;
        }
        common_batch mismatch_probe(mismatch.get());
        mismatch_probe.add(probe_a, 0, 0 , true);
        if (llama_process(mismatch.get(), LLAMA_PROCESS_TYPE_DECODE, mismatch_probe.get())) {
            LOG_ERR("%s: rejected v12 checkpoint left its destination unusable\n", __func__);
            return false;
        }
    }

    std::vector<float> restored_a;
    if (!restore_partial(checkpoint_a) || !decode_probe(probe_a, n_past, restored_a) ||
            !logits_match(oracle_a, restored_a)) {
        LOG_ERR("%s: historical checkpoint A continuation changed\n", __func__);
        return false;
    }
    // Partial state references the still-live ordinary-cache body. Restore the
    // self-contained anchor before testing another historical checkpoint;
    // checkpoint A legitimately removed B's later reference cells.
    if (!restore_live_anchor()) {
        LOG_ERR("%s: failed to reestablish live anchor before checkpoint B\n", __func__);
        return false;
    }
    std::vector<float> restored_b;
    if (!restore_partial(checkpoint_b) || !decode_probe(probe_b, checkpoint_b_past, restored_b) ||
            !logits_match(oracle_b, restored_b)) {
        LOG_ERR("%s: historical checkpoint B continuation changed\n", __func__);
        return false;
    }

    // Establish the byte baseline immediately before prepare/free so the
    // lifetime contract is isolated from unrelated state captures above.
    std::vector<uint8_t> before_abandon;
    if (!save_partial(before_abandon)) {
        LOG_ERR("%s: failed to save abandoned-plan destination baseline\n", __func__);
        return false;
    }
    {
        const llama_pos pos_before = llama_memory_seq_pos_max(llama_get_memory(context.get()), 0);
        std::unique_ptr<llama_state_seq_restore_plan, decltype(&llama_state_seq_restore_plan_free)> abandoned(
                llama_state_seq_prepare_data_ext(
                        context.get(), checkpoint_b.data(), checkpoint_b.size(), 0, partial_flags),
                llama_state_seq_restore_plan_free);
        if (!abandoned || llama_memory_seq_pos_max(llama_get_memory(context.get()), 0) != pos_before) {
            LOG_ERR("%s: abandoned restore preparation mutated the live destination\n", __func__);
            return false;
        }
        abandoned.reset();
        std::vector<uint8_t> after_abandon;
        if (!save_partial(after_abandon) || after_abandon != before_abandon) {
            LOG_ERR("%s: destroying an uncommitted restore plan changed the destination\n", __func__);
            return false;
        }
    }

    LOG("\nKVarN partial checkpoint bytes: A=%zu B=%zu live=%zu\n",
            checkpoint_a.size(), checkpoint_b.size(), live_state.size());
    LOG("KVarN partial checkpoint save ms:");
    for (const double time_ms : save_times_ms) {
        LOG(" %.3f", time_ms);
    }
    LOG("\nKVarN partial checkpoint restore ms:");
    for (const double time_ms : restore_times_ms) {
        LOG(" %.3f", time_ms);
    }
    LOG("\n");
    LOG("\nPASS: KVarN v16 host partial checkpoints are transactional with a live body anchor\n");
    return true;
}

static bool test_kvarn_unified_capacity(
        llama_model * model, const common_params & params, const llama_tokens & tokens) {
    if (params.kvarn.type == LLAMA_KVARN_TYPE_DISABLED) {
        return true;
    }

    auto context_params = common_context_params_to_llama(params);
    context_params.n_ctx = 512;
    context_params.n_batch = 128;
    context_params.n_ubatch = 128;
    context_params.n_seq_max = 2;
    context_params.kv_unified = true;
    context_params.kv_tail_tokens = 0;
    context_params.kv_tail_config = nullptr;
    auto context = llama_context_ptr{llama_init_from_model(model, context_params)};
    if (!context) {
        LOG_ERR("%s: failed to create unified KVarN capacity context\n", __func__);
        return false;
    }

    constexpr int32_t borrowed_capacity = 384;
    for (int32_t offset = 0; offset < borrowed_capacity; offset += 128) {
        common_batch batch(context.get());
        for (int32_t i = 0; i < 128; ++i) {
            const llama_token token = tokens.empty() ? llama_token(1) : tokens[(offset + i) % tokens.size()];
            batch.add(token, offset + i, 0 , false);
        }
        if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("%s: sequence 0 could not borrow unused unified KVarN capacity\n", __func__);
            return false;
        }
    }

    common_batch other(context.get());
    for (int32_t i = 0; i < 128; ++i) {
        const llama_token token = tokens.empty() ? llama_token(1) : tokens[i % tokens.size()];
        other.add(token, i, 1 , false);
    }
    if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, other.get())) {
        LOG_ERR("%s: borrowing sequence aliased the remaining unified KVarN capacity\n", __func__);
        return false;
    }

    LOG("\nPASS: unified KVarN capacity is borrowed between sequences without cross-sequence aliasing\n");
    return true;
}

static bool test_kvarn_unified_reuses_freed_groups(
        llama_model * model, const common_params & params, const llama_tokens & tokens) {
    if (params.kvarn.type == LLAMA_KVARN_TYPE_DISABLED) {
        return true;
    }

    auto context_params = common_context_params_to_llama(params);
    context_params.n_ctx = 512;
    context_params.n_batch = 128;
    context_params.n_ubatch = 128;
    context_params.n_seq_max = 2;
    context_params.kv_unified = true;
    context_params.kv_tail_tokens = 0;
    context_params.kv_tail_config = nullptr;
    auto context = llama_context_ptr{llama_init_from_model(model, context_params)};
    if (!context) {
        LOG_ERR("%s: failed to create unified KVarN reuse context\n", __func__);
        return false;
    }

    const auto decode = [&](llama_seq_id seq_id, int32_t pos0, int32_t count) {
        for (int32_t offset = 0; offset < count; offset += 128) {
            const int32_t n_tokens = std::min(128, count - offset);
            common_batch batch(context.get());
            for (int32_t i = 0; i < n_tokens; ++i) {
                const int32_t pos = pos0 + offset + i;
                const llama_token token = tokens.empty() ? llama_token(1) : tokens[pos % tokens.size()];
                batch.add(token, pos, seq_id , offset + n_tokens == count && i + 1 == n_tokens);
            }
            if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                return false;
            }
        }
        return true;
    };

    // Sequence 1 temporarily owns physical group 1 while sequence 0 advances
    // through groups 0, 2, and 3. Once sequence 1 is removed, sequence 0 must
    // wrap into the freed group without corrupting either sequence's metadata.
    if (!decode(0, 0, 128) || !decode(1, 0, 128) || !decode(0, 128, 256)) {
        LOG_ERR("%s: failed to exercise freed unified KVarN groups\n", __func__);
        return false;
    }

    auto * memory = llama_get_memory(context.get());
    if (!llama_memory_seq_rm(memory, 1, -1, -1)) {
        LOG_ERR("%s: failed to release the temporary sequence\n", __func__);
        return false;
    }
    if (!decode(0, 384, 1)) {
        LOG_ERR("%s: failed to reuse a freed unified KVarN group\n", __func__);
        return false;
    }
    if (llama_memory_seq_pos_max(memory, 0) != 384 || llama_memory_seq_pos_max(memory, 1) != -1) {
        LOG_ERR("%s: freed-group reuse corrupted sequence positions\n", __func__);
        return false;
    }
    const float * logits = llama_get_logits_ith(context.get(), -1);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (!logits || !std::all_of(logits, logits + n_vocab, [](float value) { return std::isfinite(value); })) {
        LOG_ERR("%s: freed-group reuse produced invalid continuation logits\n", __func__);
        return false;
    }

    LOG("\nPASS: unified KVarN reuses freed groups with valid sequence state and logits\n");
    return true;
}

static bool test_tail_state_v1_compatibility(llama_model * model, const common_params & params) {
    const char * path = std::getenv("KV_TAIL_TEST_V1_STATE");
    if (!path || !*path || params.kv_tail_tokens.empty() || std::stoul(params.kv_tail_tokens) == 0) {
        return true;
    }
    auto context = llama_context_ptr{llama_init_from_model(model, common_context_params_to_llama(params))};
    if (!context) {
        LOG_ERR("%s: failed to create v1 compatibility context\n", __func__);
        return false;
    }
    std::vector<llama_token> saved_tokens(std::max<uint32_t>(params.n_ctx, params.n_batch));
    size_t token_count = 0;
    if (!llama_state_load_file(context.get(), path, saved_tokens.data(), saved_tokens.size(), &token_count)) {
        LOG_ERR("%s: failed to load v1 tail state '%s'\n", __func__, path);
        return false;
    }
    llama_kv_tail_coverage_info coverage{};
    if (!llama_kv_tail_get_coverage(context.get(), 0, 0, &coverage) || coverage.exact == 0 ||
            (coverage.degradation_flags & LLAMA_KV_TAIL_DEGRADED_STATE_RESTORE) == 0) {
        LOG_ERR("%s: v1 state upgraded missing provenance (exact=%u flags=%u)\n",
                __func__, coverage.exact, coverage.degradation_flags);
        return false;
    }
    LOG("\nPASS: v1 tail state loads with conservative degradation provenance\n");
    return true;
}

// Test 1: baseline
// - decode all but the last token
// - save state to disk
// - decode the last token
// - generate n_predict tokens
static generation_result test_baseline(struct llama_model * model, const struct common_params & params, const llama_tokens & tokens) {
    auto params_ctx = common_context_params_to_llama(params);
    params_ctx.n_seq_max = 2;
    auto ctx = llama_context_ptr{llama_init_from_model(model, params_ctx)};
    if (!ctx) {
        LOG_ERR("%s: failed to create baseline context\n", __func__);
        return {};
    }

    auto sparams = llama_sampler_chain_default_params();
    auto smpl = llama_sampler_ptr{llama_sampler_chain_init(sparams)};
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(params.sampling.seed));

    auto n_past = 0;
    if (!common_prompt_batch_decode(ctx.get(), tokens, (int)tokens.size(), n_past, params.n_batch, params.out_file, true)) {
        LOG_ERR("%s: failed to decode prompt\n", __func__);
        return {};
    }

    LOGV(LOG_LEVEL_INFO, "\n=== Test 1: baseline ===\n");

    return generate_tokens(ctx.get(), smpl.get(), n_past, params.n_predict, 0);
}


// Test 2: sequence removal isolation
// - decode the same prefix into two sequences
// - remove sequence 0
// - verify that sequence 1 remains unchanged
static bool test_seq_rm_isolated(
        struct llama_model         * model,
        const struct common_params & params,
        const llama_tokens         & tokens) {
    if (params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED) {
        return true;
    }
    if (llama_model_is_diffusion(model)) {
        LOG("\n=== Test 2: sequence removal isolation (SKIP: diffusion model) ===\n");
        return true;
    }
    auto params_ctx = common_context_params_to_llama(params);
    params_ctx.n_ctx      = 256;
    params_ctx.n_seq_max  = 2;
    params_ctx.kv_unified = true;

    auto ctx = llama_context_ptr{llama_init_from_model(model, params_ctx)};
    if (!ctx) {
        LOG_ERR("%s: failed to create context\n", __func__);
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\n=== Test 2: sequence removal isolation ===\n");

    // Diffusion architectures do not use persistent sequence memory. There is
    // consequently no state for one sequence to corrupt when another is removed.
    if (!llama_get_memory(ctx.get())) {
        LOG("PASS (no persistent sequence memory)\n");
        return true;
    }

    const size_t n_tokens = tokens.size() < 128 ? tokens.size() : 128;
    for (llama_seq_id seq_id = 0; seq_id < 2; ++seq_id) {
        common_batch batch(ctx.get());
        for (size_t i = 0; i < n_tokens; ++i) {
            batch.add(tokens[i], i, seq_id, i == n_tokens - 1);
        }

        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("%s: failed to decode prompt for sequence %d\n", __func__, seq_id);
            return false;
        }
    }

    const auto get_seq_state = [&](llama_seq_id seq_id, std::vector<uint8_t> & state) {
        const size_t state_size = llama_state_seq_get_size(ctx.get(), seq_id);
        if (state_size == 0) {
            LOG_ERR("%s: sequence state is empty\n", __func__);
            return false;
        }

        state.resize(state_size);
        const size_t ncopy = llama_state_seq_get_data(ctx.get(), state.data(), state.size(), seq_id);
        if (ncopy != state.size()) {
            LOG_ERR("%s: sequence state length %zu does not match expected length %zu\n",
                    __func__, ncopy, state.size());
            return false;
        }

        return true;
    };

    std::vector<uint8_t> state_before;
    if (!get_seq_state(1, state_before)) {
        return false;
    }

    if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1)) {
        LOG_ERR("%s: failed to remove sequence 0\n", __func__);
        return false;
    }

    std::vector<uint8_t> state_after;
    if (!get_seq_state(1, state_after)) {
        return false;
    }

    if (state_before != state_after) {
        LOG_ERR("%s: removing sequence 0 changed sequence 1\n", __func__);
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "PASS\n");
    return true;
}


// Test 3: state load
// - create a new context
// - load state from file
// - replay the last prompt token
// - generate n_predict tokens and compare against expected result
static bool test_state_load(struct llama_model * model, const struct common_params & params, const llama_tokens & tokens, const generation_result & expected_result) {
    auto params_ctx = common_context_params_to_llama(params);
    params_ctx.n_seq_max = 2;
    auto ctx = llama_context_ptr{llama_init_from_model(model, params_ctx)};
    if (!ctx) {
        LOG_ERR("%s: failed to create state-load context\n", __func__);
        return false;
    }

    auto sparams = llama_sampler_chain_default_params();
    auto smpl = llama_sampler_ptr{llama_sampler_chain_init(sparams)};
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(params.sampling.seed));

    LOGV(LOG_LEVEL_INFO, "\n=== Test 3: state load ===\n");

    // Load state from file
    llama_tokens unused_sts(tokens.size());
    size_t n_token_count_out = 0;

    if (!llama_state_load_file(ctx.get(), params.out_file.data(), unused_sts.data(), unused_sts.size(), &n_token_count_out)) {
        LOG_ERR("\n%s: failed to load state\n", __func__);
        return false;
    }

    LOG_TRC("%s: loaded state with %zu tokens\n", __func__, n_token_count_out);

    // Replay last token
    int n_past = (int) n_token_count_out - 1;
    if (!common_replay_last_token(ctx.get(), tokens.back(), n_past)) {
        return false;
    }
    n_past++;

    // Generate tokens and compare logits against the baseline
    if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, params.n_predict, 0, expected_result)) {
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\nPASS\n");
    return true;
}


// Test 4: seq copy (host)
// - create a multi-seq context
// - load state from file
// - replay the last prompt token
// - migrate KV cache from seq 0 to seq 1 via the CPU path
// - generate n_predict tokens on seq 1 and compare against expected result
static bool test_seq_cp_host(struct llama_model * model, const struct common_params & params, const llama_tokens & tokens, const generation_result & expected_result) {
    if (llama_model_is_diffusion(model)) {
        LOG("\n=== Test 4: seq copy (host) (SKIP: diffusion model) ===\n");
        return true;
    }
    auto params_ctx = common_context_params_to_llama(params);
    params_ctx.n_seq_max = 2;
    auto ctx = llama_context_ptr{llama_init_from_model(model, params_ctx)};
    if (!ctx) {
        LOG_ERR("%s: failed to create host sequence-copy context\n", __func__);
        return false;
    }

    auto sparams = llama_sampler_chain_default_params();
    auto smpl = llama_sampler_ptr{llama_sampler_chain_init(sparams)};
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(params.sampling.seed));

    LOGV(LOG_LEVEL_INFO, "\n=== Test 4: seq copy (host) ===\n");

    // Load state from file
    llama_tokens unused_sts(tokens.size());
    size_t n_token_count_out = 0;

    if (!llama_state_load_file(ctx.get(), params.out_file.data(), unused_sts.data(), unused_sts.size(), &n_token_count_out)) {
        LOG_ERR("\n%s: failed to load state\n", __func__);
        return false;
    }

    LOG_TRC("%s: loaded state with %zu tokens\n", __func__, n_token_count_out);

    // Replay last token
    int n_past = (int) n_token_count_out - 1;
    if (!common_replay_last_token(ctx.get(), tokens.back(), n_past)) {
        return false;
    }
    n_past++;

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * logits_before_ptr = llama_get_logits_ith(ctx.get(), -1);
    std::vector<float> logits_before(logits_before_ptr, logits_before_ptr + n_vocab);

    // Migrate KV cache from seq 0 to seq 1 (CPU path)
    {
        std::vector<uint8_t> seq_store(llama_state_seq_get_size(ctx.get(), 0));
        const size_t ncopy = llama_state_seq_get_data(ctx.get(), seq_store.data(), seq_store.size(), 0);
        if (ncopy != seq_store.size()) {
            LOG_ERR("\n%s: seq copy data length %zd does not match expected length %zd\n", __func__, ncopy, seq_store.size());
            return false;
        }
        LOG_TRC("%s: seq 0 copied, %zd bytes\n", __func__, ncopy);

        llama_memory_clear(llama_get_memory(ctx.get()), true);
        LOG_TRC("%s: kv cache cleared\n", __func__);

        const size_t nset = llama_state_seq_set_data(ctx.get(), seq_store.data(), seq_store.size(), 1);
        if (nset != seq_store.size()) {
            LOG_ERR("\n%s: seq set data length %zd does not match expected length %zd\n", __func__, nset, seq_store.size());
            return false;
        }
        LOG_TRC("%s: seq 1 restored, %zd bytes\n", __func__, nset);
    }

    const float * logits_after = llama_get_logits_ith(ctx.get(), -1);
    // Synthetic model fixtures can produce NaN logits. Compare their bits: sequence migration
    // must not mutate the existing output, including any NaN payloads.
    if (std::memcmp(logits_before.data(), logits_after, logits_before.size() * sizeof(float)) != 0) {
        LOG_ERR("\n%s: state-only sequence migration changed output logits\n", __func__);
        return false;
    }

    // Generate tokens and compare logits against the baseline
    if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, params.n_predict, 1, expected_result)) {
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\nPASS\n");
    return true;
}


// Test 5: seq copy (device)
// - create a multi-seq context
// - load state from file
// - replay the last prompt token
// - migrate KV cache from seq 0 to seq 1 via the on-device path
// - generate n_predict tokens on seq 1 and compare against expected result
static bool test_seq_cp_device(struct llama_model * model, const struct common_params & params, const llama_tokens & tokens, const generation_result & expected_result) {
    if (llama_model_is_diffusion(model)) {
        LOG("\n=== Test 5: seq copy (device) (SKIP: diffusion model) ===\n");
        return true;
    }
    auto params_ctx = common_context_params_to_llama(params);
    params_ctx.n_seq_max = 2;
    auto ctx = llama_context_ptr{llama_init_from_model(model, params_ctx)};
    if (!ctx) {
        LOG_ERR("%s: failed to create device sequence-copy context\n", __func__);
        return false;
    }

    auto sparams = llama_sampler_chain_default_params();
    auto smpl = llama_sampler_ptr{llama_sampler_chain_init(sparams)};
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(params.sampling.seed));

    LOGV(LOG_LEVEL_INFO, "\n=== Test 5: seq copy (device) ===\n");

    // Load state from file
    llama_tokens unused_sts(tokens.size());
    size_t n_token_count_out = 0;

    if (!llama_state_load_file(ctx.get(), params.out_file.data(), unused_sts.data(), unused_sts.size(), &n_token_count_out)) {
        LOG_ERR("\n%s: failed to load state\n", __func__);
        return false;
    }

    LOG_TRC("%s: loaded state with %zu tokens\n", __func__, n_token_count_out);

    // Replay last token
    int n_past = (int) n_token_count_out - 1;
    if (!common_replay_last_token(ctx.get(), tokens.back(), n_past)) {
        return false;
    }
    n_past++;


    // Migrate KV cache from seq 0 to seq 1 (on-device path)
    {
        std::vector<uint8_t> seq_store(llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
        const size_t ncopy = llama_state_seq_get_data_ext(ctx.get(), seq_store.data(), seq_store.size(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
        if (ncopy != seq_store.size()) {
            LOG_ERR("\n%s: seq copy data length %zd does not match expected length %zd\n", __func__, ncopy, seq_store.size());
            return false;
        }
        LOG_TRC("%s: seq 0 copied, %zd bytes\n", __func__, ncopy);

        llama_memory_clear(llama_get_memory(ctx.get()), true);
        LOG_TRC("%s: kv cache cleared\n", __func__);

        const size_t nset = llama_state_seq_set_data_ext(ctx.get(), seq_store.data(), seq_store.size(), 1, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
        if (nset != seq_store.size()) {
            LOG_ERR("\n%s: seq set data length %zd does not match expected length %zd\n", __func__, nset, seq_store.size());
            return false;
        }
        LOG_TRC("%s: seq 1 restored, %zd bytes\n", __func__, nset);
    }

    // Generate tokens and compare logits against the baseline
    if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, params.n_predict, 1, expected_result)) {
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\nPASS\n");
    return true;
}


// Test 6/7: seq copy (scatter)
// - decode the same prefix on two sequences, interleaving seq 0 cells between the seq 1 cells
// - save the seq 1 state, free the interleaved seq 0 cells, and restore via the given io path
// - the restore destination is non-contiguous: scatter reads are batched per contiguous run
// - save again on the host and compare the two blobs byte for byte
static bool test_seq_cp_scatter(struct llama_model * model, const struct common_params & params, const llama_tokens & tokens, int test_num, bool on_device) {
    if (params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED) {
        LOG("\n=== Test %d: seq copy (%s, scatter) (SKIP: full KVarN state requires an exclusive stream) ===\n",
                test_num, on_device ? "device" : "host");
        return true;
    }
    if (llama_model_is_diffusion(model)) {
        LOG("\n=== Test %d: seq copy (%s, scatter) (SKIP: diffusion model) ===\n", test_num,
                on_device ? "device" : "host");
        return true;
    }
    auto params_ctx = common_context_params_to_llama(params);
    // Unified KVarN needs enough 128-token groups to stage both sequences.
    params_ctx.n_ctx      = params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED ? 512 : 256;
    params_ctx.n_seq_max  = 2;
    params_ctx.kv_unified = true;
    auto ctx = llama_context_ptr{llama_init_from_model(model, params_ctx)};
    if (!ctx) {
        LOG_ERR("%s: failed to create %s scatter context (n_ctx=%u)\n", __func__,
                params.kvarn.type == LLAMA_KVARN_TYPE_DISABLED ? "standard" : "KVarN",
                params_ctx.n_ctx);
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\n=== Test %d: seq copy (%s, scatter) ===\n", test_num, on_device ? "device" : "host");

    const uint32_t self_flags = params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED ?
        LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED : LLAMA_STATE_SEQ_FLAGS_NONE;
    const uint32_t flags = self_flags | (on_device ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE);

    auto decode_one = [&](llama_token tok, int pos, llama_seq_id seq) {
        common_batch batch(ctx.get());
        batch.add(tok, pos, seq, true);
        return llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    };

    // seq 0 cells 0,1,4 interleave the seq 1 cells 2,3,5
    if (!decode_one(tokens[0], 0, 0) ||
        !decode_one(tokens[1], 1, 0) ||
        !decode_one(tokens[0], 0, 1) ||
        !decode_one(tokens[1], 1, 1) ||
        !decode_one(tokens[2], 2, 0) ||
        !decode_one(tokens[2], 2, 1)) {
        LOG_ERR("%s: failed to build interleaved state\n", __func__);
        return false;
    }

    const auto get_seq_state = [&](llama_seq_id seq_id, uint32_t fl, std::vector<uint8_t> & state) {
        const size_t state_size = llama_state_seq_get_size_ext(ctx.get(), seq_id, fl);
        if (state_size == 0) {
            LOG_ERR("%s: sequence state is empty\n", __func__);
            return false;
        }

        state.resize(state_size);
        const size_t ncopy = llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), seq_id, fl);
        if (ncopy != state.size()) {
            LOG_ERR("%s: sequence state length %zu does not match expected length %zu\n",
                    __func__, ncopy, state.size());
            return false;
        }

        return true;
    };

    // host blob: contains the KV data, used for the byte-for-byte comparison
    std::vector<uint8_t> state_before;
    if (!get_seq_state(1, self_flags, state_before)) {
        return false;
    }

    // save via the io path under test
    std::vector<uint8_t> state_save;
    if (!get_seq_state(1, flags, state_save)) {
        return false;
    }
    LOG_TRC("%s: seq 1 saved via %s, %zu bytes\n", __func__, on_device ? "device" : "host", state_save.size());

    // free seq 0's cells so the ring is fragmented: the restore destination (seq 1's interleaved cells) stays non-contiguous
    if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1)) {
        LOG_ERR("%s: failed to remove sequence 0\n", __func__);
        return false;
    }

    // restore via the io path under test
    const size_t nset = llama_state_seq_set_data_ext(ctx.get(), state_save.data(), state_save.size(), 1, flags);
    if (nset != state_save.size()) {
        LOG_ERR("%s: seq set data length %zu does not match expected length %zu\n", __func__, nset, state_save.size());
        return false;
    }
    LOG_TRC("%s: seq 1 restored via %s, %zu bytes\n", __func__, on_device ? "device" : "host", nset);

    std::vector<uint8_t> state_after;
    if (!get_seq_state(1, self_flags, state_after)) {
        return false;
    }

    // the blob is serialized in sequence cell order, so identical bytes iff the restore wrote the same KV
    if (state_before.size() != state_after.size() || memcmp(state_before.data(), state_after.data(), state_before.size()) != 0) {
        LOG_ERR("\n%s: error: restored KV state is not byte-identical to the saved state\n", __func__);
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\nPASS\n");
    return true;
}


// Test 8: state blob round-trip
// compares blobs rather than generated text: a partially restored cell still decodes to plausible tokens
static bool test_state_roundtrip(struct llama_model * model, const struct common_params & params, const llama_tokens & tokens) {
    auto params_ctx = common_context_params_to_llama(params);
    auto ctx = llama_context_ptr{llama_init_from_model(model, params_ctx)};

    LOGV(LOG_LEVEL_INFO, "\n=== Test 8: state blob round-trip ===\n");

    if (!llama_get_memory(ctx.get())) {
        LOG("SKIP: model has no persistent sequence memory\n");
        return true;
    }

    common_batch batch = common_batch_get_one(ctx.get(), tokens);
    if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("\n%s: failed to decode prompt\n", __func__);
        return false;
    }

    std::vector<uint8_t> blob_a(llama_state_seq_get_size(ctx.get(), 0));
    const size_t n_a = llama_state_seq_get_data(ctx.get(), blob_a.data(), blob_a.size(), 0);
    if (n_a != blob_a.size()) {
        LOG_ERR("\n%s: saved %zu bytes, expected %zu\n", __func__, n_a, blob_a.size());
        return false;
    }

    if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1)) {
        LOG_ERR("\n%s: failed to erase seq 0\n", __func__);
        return false;
    }

    if (llama_state_seq_set_data(ctx.get(), blob_a.data(), blob_a.size(), 0) != blob_a.size()) {
        LOG_ERR("\n%s: failed to restore seq 0\n", __func__);
        return false;
    }

    std::vector<uint8_t> blob_b(llama_state_seq_get_size(ctx.get(), 0));
    const size_t n_b = llama_state_seq_get_data(ctx.get(), blob_b.data(), blob_b.size(), 0);
    if (n_b != n_a) {
        LOG_ERR("\n%s: re-saved %zu bytes, expected %zu\n", __func__, n_b, n_a);
        return false;
    }

    size_t n_diff = 0;
    size_t i_diff = 0;
    for (size_t i = 0; i < n_a; i++) {
        if (blob_a[i] != blob_b[i]) {
            if (n_diff == 0) {
                i_diff = i;
            }
            n_diff++;
        }
    }

    if (n_diff > 0) {
        LOG_ERR("\n%s: state changed across a restore: %zu of %zu bytes differ, first at offset %zu\n",
                __func__, n_diff, n_a, i_diff);
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\nPASS\n");
    return true;
}


// column headers for the --models table, one per test, in the order they are run
static const std::vector<const char *> test_names = {
    "baseline", "seq_rm", "state_load", "cp_h", "cp_d", "cp_h_s", "cp_d_s", "rt", "rf", "rot",
};

// overwrite the tensor data with 0xff bytes (NaN when read as f16/f32), so that the restore fails
static bool corrupt_state(std::vector<uint8_t> & data, bool quantized_v) {
    if (data.size() < 3*4096) {
        LOG_ERR("%s: state of %zu bytes is too small to corrupt\n", __func__, data.size());
        return false;
    }

    if (quantized_v) {
        // Quantized cache data cannot carry a NaN marker; a truncated frame
        // still verifies that an incomplete restore cannot publish writes.
        data.pop_back();
    } else {
        std::fill(data.begin() + 4096, data.end() - data.size()/4, 0xff);
    }
    return true;
}


// Test 9: state restore failure
// a failed restore must leave the sequence empty and must not change the logits of other sequences
static bool test_state_restore_failure(struct llama_model * model, const struct common_params & params, const llama_tokens & tokens) {
    auto params_ctx = common_context_params_to_llama(params);
    // Unified KVarN reserves two 128-token staging groups per sequence.
    params_ctx.n_ctx      = params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED ? 1024 : 256;
    params_ctx.n_seq_max  = 4;
    params_ctx.kv_unified = true;

    // Without flash attention, leaked corrupt data is visible as NaN logits.
    // Quantized V caches require flash attention, so retain it for those cases
    // and still compare the unaffected sequence's logits after failed restore.
    if (!ggml_is_quantized(params_ctx.type_v)) {
        params_ctx.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    auto ctx = llama_context_ptr{llama_init_from_model(model, params_ctx)};
    if (!ctx) {
        LOG_ERR("%s: failed to create context\n", __func__);
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\n=== Test 9: state restore failure ===\n");

    llama_memory_t mem = llama_get_memory(ctx.get());
    if (mem == nullptr) {
        LOGV(LOG_LEVEL_INFO, "PASS (model has no memory)\n");
        return true;
    }

    const auto decode = [&](const llama_tokens & inp, llama_seq_id seq_id, std::vector<float> * logits_out) {
        common_batch batch(ctx.get());
        for (size_t i = 0; i < inp.size(); ++i) {
            batch.add(inp[i], i, seq_id, i == inp.size() - 1);
        }

        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("%s: failed to decode on sequence %d\n", __func__, seq_id);
            return false;
        }

        if (logits_out && !get_current_logits(ctx.get(), *logits_out)) {
            LOG_ERR("%s: failed to get logits\n", __func__);
            return false;
        }

        return true;
    };

    const llama_tokens tokens_save  (tokens.begin(), tokens.begin() + std::min<size_t>(24, tokens.size()));
    const llama_tokens tokens_verify(tokens.end() - std::min<size_t>(8, tokens.size()), tokens.end());

    // the registered tests share a working directory, so the state file is named after the model
    const std::string path = "state-restore-failure." + std::filesystem::path(params.model.path).filename().string() + ".tmp.bin";

    llama_memory_clear(mem, true);

    std::vector<float> baseline;
    if (!decode(tokens_verify, 1, &baseline)) {
        return false;
    }

    const std::vector<std::pair<const char *, std::function<bool()>>> cases = {
        { "buffer", [&]() {
            std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
            GGML_ASSERT(llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) == state.size());
            llama_memory_seq_rm(mem, 0, -1, -1);

            if (!corrupt_state(state, ggml_is_quantized(params_ctx.type_v))) {
                return false;
            }

            return llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 0) == 0;
        }},
        { "file", [&]() {
            GGML_ASSERT(llama_state_seq_save_file(ctx.get(), path.c_str(), 0, tokens_save.data(), tokens_save.size()) > 0);
            llama_memory_seq_rm(mem, 0, -1, -1);

            std::vector<uint8_t> data;
            {
                std::ifstream f(path, std::ios::binary);
                data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            }

            if (!corrupt_state(data, ggml_is_quantized(params_ctx.type_v))) {
                std::remove(path.c_str());
                return false;
            }

            {
                std::ofstream f(path, std::ios::binary);
                f.write((const char *) data.data(), data.size());
            }

            llama_tokens tokens_out(tokens_save.size());
            size_t n_token_count = 0;
            const size_t nread = llama_state_seq_load_file(ctx.get(), path.c_str(), 0, tokens_out.data(), tokens_out.size(), &n_token_count);
            std::remove(path.c_str());

            return nread == 0;
        }},
    };

    for (const auto & [name, restore_failed] : cases) {
        llama_memory_clear(mem, true);

        if (!decode(tokens_save, 0, nullptr)) {
            return false;
        }

        if (!restore_failed()) {
            LOG_ERR("%s: %s: restoring a corrupted state did not fail\n", __func__, name);
            return false;
        }

        if (llama_memory_seq_pos_max(mem, 0) != -1) {
            LOG_ERR("%s: %s: sequence not empty after failed restore\n", __func__, name);
            return false;
        }

        std::vector<float> logits;
        if (!decode(tokens_verify, 1, &logits)) {
            return false;
        }

        float  diff_max = 0.0f;
        size_t n_nan    = 0;
        for (size_t i = 0; i < logits.size(); ++i) {
            if (std::isnan(logits[i]) || std::isnan(baseline[i])) {
                n_nan++;
            } else {
                diff_max = std::max(diff_max, std::fabs(logits[i] - baseline[i]));
            }
        }

        if (n_nan > 0 || diff_max > 1e-6f) {
            LOG_ERR("%s: %s: logits changed after failed restore (max diff = %g, nan = %zu)\n", __func__, name, diff_max, n_nan);
            return false;
        }

        LOG_TRC("%s: %s: logits match (max diff = %g)\n", __func__, name, diff_max);
    }

    LOGV(LOG_LEVEL_INFO, "\nPASS\n");
    return true;
}


// Test 10: state rotation
// a KV state saved with attention rotation enabled must restore only into a context with the same setting;
// note: rotation is only active for quantized KV caches with a head size that is a multiple of 64,
//       for other models the restore into the rotation-disabled context is valid and the test passes vacuously
static bool test_state_rotation(struct llama_model * model, const struct common_params & params) {
    LOGV(LOG_LEVEL_INFO, "\n=== Test 10: state rotation ===\n");

    const std::string attn_rot_disable = common_get_env("LLAMA_ATTN_ROT_DISABLE");
    const auto make_context = [&](ggml_type type_k, ggml_type type_v, bool disable_rotation) {
        common_set_env("LLAMA_ATTN_ROT_DISABLE", disable_rotation ? "1" : "0");
        auto params_ctx = common_context_params_to_llama(params);
        params_ctx.n_ctx    = 32;
        params_ctx.n_batch  = 1;
        params_ctx.n_ubatch = 1;
        params_ctx.type_k   = type_k;
        params_ctx.type_v   = type_v;
        params_ctx.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        return llama_context_ptr(llama_init_from_model(model, params_ctx));
    };

    std::vector<std::pair<ggml_type, ggml_type>> type_pairs;
    for (const auto & types : { std::pair{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0} }) {
        if (make_context(types.first, types.second, false)) {
            type_pairs.push_back(types);
        }
    }
    if (type_pairs.empty()) {
        LOG_WRN("%s: no supported quantized KV cache type combination - skipping\n", __func__);
        return true;
    }

    bool success = true;
    for (const auto & types : type_pairs) {
        auto src = make_context(types.first, types.second, false);
        if (!src) {
            LOG_ERR("%s: failed to create source context\n", __func__);
            success = false;
            break;
        }

        llama_token token = 0;
        if (llama_decode(src.get(), llama_batch_get_one(&token, 1))) {
            LOG_ERR("%s: failed to decode token\n", __func__);
            success = false;
            break;
        }

        const size_t state_size = llama_state_seq_get_size(src.get(), 0);
        if (state_size == 0) {
            continue; // no KV state to test
        }

        std::vector<uint8_t> state(state_size);
        if (llama_state_seq_get_data(src.get(), state.data(), state.size(), 0) != state.size()) {
            LOG_ERR("%s: failed to save sequence state\n", __func__);
            success = false;
            break;
        }

        auto matching = make_context(types.first, types.second, false);
        if (!matching || llama_state_seq_set_data(matching.get(), state.data(), state.size(), 0) != state.size()) {
            LOG_ERR("%s: failed to restore matching rotation\n", __func__);
            success = false;
            break;
        }

        auto mismatched = make_context(types.first, types.second, true);
        if (!mismatched) {
            LOG_ERR("%s: failed to create mismatched rotation context\n", __func__);
            success = false;
            break;
        }
        if (llama_state_seq_set_data(mismatched.get(), state.data(), state.size(), 0) != 0) {
            LOG_TRC("%s: state restored into rotation-disabled context, model does not use attention rotation\n", __func__);
        }
    }
    common_set_env("LLAMA_ATTN_ROT_DISABLE", attn_rot_disable);

    if (!success) {
        return false;
    }

    LOGV(LOG_LEVEL_INFO, "\nPASS\n");
    return true;
}

struct test_suite {
    std::vector<test_status> results;

    bool all_passed() const {
        return results.size() == test_names.size() &&
                std::any_of(results.begin(), results.end(), [](test_status s) { return s == test_status::PASS; }) &&
                std::none_of(results.begin(), results.end(), [](test_status s) { return s == test_status::FAIL; });
    }
};

// Run the full save/load test suite (tests 1-10) for a single model.
// Returns the per-test results.
static test_suite run_save_load_tests_for_model(const std::string & model_path, const struct common_params & base_params) {
    test_suite suite;
    const auto fail_suite = [&]() {
        suite.results.assign(test_names.size(), test_status::FAIL);
        return suite;
    };

    struct common_params params = base_params;
    params.model.path = model_path;

    static std::atomic<uint64_t> s_file_seq{0};
    const auto pid =
#ifdef _WIN32
        _getpid();
#else
        getpid();
#endif
    params.out_file = "dump_state_" + std::to_string(pid) + "_" + std::to_string(s_file_seq.fetch_add(1)) + ".bin";

    struct file_cleaner {
        std::string path;
        ~file_cleaner() {
            if (!path.empty()) {
                std::remove(path.c_str());
            }
        }
    } cleaner{params.out_file};

    auto llama_init = common_init_from_params(params, true);
    auto * model = llama_init->model();

    if (model == nullptr) {
        LOG_ERR("%s: failed to init model '%s'\n", __func__, model_path.c_str());
        return fail_suite();
    }

    GGML_ASSERT(llama_init->context() == nullptr);

    // Tokenize prompt or generate random tokens
    llama_tokens tokens;
    if (params.prompt.empty()) {
        const int n_prompt = params.n_batch;

        // this path is useful for model files that do not have a tokenizer
        LOG_INF("%s: no prompt provided, generating %d (n_batch) random tokens\n", __func__, n_prompt);

        const auto * vocab = llama_model_get_vocab(model);
        const auto n_vocab = llama_vocab_n_tokens(vocab);

        std::mt19937 rng(params.sampling.seed);
        std::uniform_int_distribution<llama_token> dist(0, n_vocab - 1);
        for (int i = 0; i < n_prompt; i++) {
            tokens.push_back(dist(rng));
        }
    } else {
        LOG_INF("%s: tokenizing prompt '%s'\n", __func__, params.prompt.c_str());

        auto ctx = llama_context_ptr{llama_init_from_model(model, common_context_params_to_llama(params))};
        if (!ctx) {
            LOG_ERR("%s: failed to create prompt-tokenization context\n", __func__);
            return fail_suite();
        }
        tokens = common_tokenize(ctx.get(), params.prompt, true);
    }

    LOG_INF("%s: the input prompt is %d tokens\n", __func__, (int)tokens.size());

    if (std::getenv("KVARN_TEST_HYBRID_PARTIAL_ONLY")) {
        if (!test_kvarn_partial_checkpoint_history(model, params, tokens, true)) {
            return fail_suite();
        }
        LOG("\nPASS: targeted HYBRID single-stream partial checkpoint validation completed.\n");
        suite.results.assign(test_names.size(), test_status::SKIP);
        suite.results[0] = test_status::PASS;
        return suite;
    }

    // Test 1: baseline (saves state to disk)
    auto result_baseline = test_baseline(model, params, tokens);
    if (!test_kvarn_partial_checkpoint_history(model, params, tokens)) {
        return fail_suite();
    }
    if (std::getenv("KVARN_TEST_PARTIAL_CHECKPOINT_ONLY")) {
        LOG("\nPASS: targeted KVarN partial checkpoint validation completed.\n");
        suite.results.assign(test_names.size(), test_status::SKIP);
        suite.results[0] = test_status::PASS;
        return suite;
    }
    if (!test_kvarn_unified_capacity(model, params, tokens)) {
        return fail_suite();
    }
    if (!test_kvarn_unified_reuses_freed_groups(model, params, tokens)) {
        return fail_suite();
    }
    suite.results.push_back(result_baseline.empty() ? test_status::FAIL : test_status::PASS);

    if (!test_tail_state_contract(model, params, tokens)) {
        return fail_suite();
    }
    if (!test_cross_ubatch_tail_state(model, params, tokens, 128, 512) ||
            !test_cross_ubatch_tail_state(model, params, tokens, 512, 128)) {
        return fail_suite();
    }
    if (!test_tail_copy_is_immediately_saveable(model, params, tokens, true) ||
            !test_tail_copy_is_immediately_saveable(model, params, tokens, false)) {
        return fail_suite();
    }
    if (!test_tail_state_v1_compatibility(model, params)) {
        return fail_suite();
    }
    if (!test_kvarn_full_window_native_exact(model, params, tokens)) {
        return fail_suite();
    }
    // Test 2: sequence removal isolation
    suite.results.push_back(test_seq_rm_isolated(model, params, tokens) ? test_status::PASS : test_status::FAIL);

    if (!result_baseline.empty()) {
        // Test 3: state load
        suite.results.push_back(test_state_load(model, params, tokens, result_baseline) ? test_status::PASS : test_status::FAIL);

        // Test 4: seq copy (host)
        suite.results.push_back(test_seq_cp_host(model, params, tokens, result_baseline) ? test_status::PASS : test_status::FAIL);

        // Test 5: seq copy (device)
        suite.results.push_back(test_seq_cp_device(model, params, tokens, result_baseline) ? test_status::PASS : test_status::FAIL);
    } else {
        // tests 3-5 depend on the baseline result and the state file it saves
        suite.results.push_back(test_status::SKIP);
        suite.results.push_back(test_status::SKIP);
        suite.results.push_back(test_status::SKIP);
    }

    // Test 6: seq copy (host, scatter)
    suite.results.push_back(test_seq_cp_scatter(model, params, tokens, 6, false) ? test_status::PASS : test_status::FAIL);

    // Test 7: seq copy (device, scatter)
    suite.results.push_back(test_seq_cp_scatter(model, params, tokens, 7, true) ? test_status::PASS : test_status::FAIL);

    // Test 8: state blob round-trip
    suite.results.push_back(test_state_roundtrip(model, params, tokens) ? test_status::PASS : test_status::FAIL);

    // Test 9: state restore failure
    suite.results.push_back(test_state_restore_failure(model, params, tokens) ? test_status::PASS : test_status::FAIL);

    // Test 10: state rotation
    suite.results.push_back(test_state_rotation(model, params) ? test_status::PASS : test_status::FAIL);

    return suite;
}




// Legacy-shaped batches exercise malformed-bootstrap diagnostics as well as valid input.
// Keep ownership local while the production paths use common_batch.
class llama_batch_ptr {
    llama_batch batch_;
public:
    llama_batch_ptr(int32_t capacity, int32_t embedding, int32_t sequences)
        : batch_(llama_batch_init(capacity, embedding, sequences)) {}
    ~llama_batch_ptr() { llama_batch_free(batch_); }
    llama_batch_ptr(const llama_batch_ptr &) = delete;
    llama_batch_ptr & operator=(const llama_batch_ptr &) = delete;
    llama_batch & get() { return batch_; }
};

struct weight_binding {
    ggml_tensor * tensor;
    ggml_backend_buffer_t buffer;
    void * data;
    size_t bytes;
};

static bool weights_bound(const std::vector<weight_binding> & weights, bool original) {
    for (const auto & w : weights) {
        if (!w.tensor->buffer || !w.tensor->data || ggml_nbytes(w.tensor) != w.bytes ||
                (original && (w.tensor->buffer != w.buffer || w.tensor->data != w.data))) {
            LOG_ERR("lifecycle: weight binding changed for %s\n", w.tensor->name);
            return false;
        }
    }
    return true;
}

static bool weights_hash(const std::vector<weight_binding> & weights, uint64_t & hash) {
    if (!weights_bound(weights, false)) {
        return false;
    }
    std::vector<uint8_t> block(4 * 1024 * 1024);
    hash = 14695981039346656037ULL;
    for (const auto & w : weights) {
        for (size_t offset = 0; offset < w.bytes;) {
            const size_t size = std::min(block.size(), w.bytes - offset);
            ggml_backend_tensor_get(w.tensor, block.data(), offset, size);
            for (size_t i = 0; i < size; ++i) {
                hash = (hash ^ block[i]) * 1099511628211ULL;
            }
            offset += size;
        }
    }
    return true;
}

static bool mtp_unbound(llama_model * model, const std::vector<weight_binding> & weights) {
    const auto info = llama_model_mtp_weights_get_info(model);
    if (info.resident || info.allocated_bytes || info.gpu_allocated_bytes || info.host_bytes == 0) {
        LOG_ERR("lifecycle: MTP allocations survived eviction\n");
        return false;
    }
    for (const auto & w : weights) {
        if (w.tensor->buffer || w.tensor->data || w.tensor->extra) {
            LOG_ERR("lifecycle: stale MTP binding %s\n", w.tensor->name);
            return false;
        }
    }
    return true;
}

static bool test_mtp_carry(common_init_result & init, common_speculative_ptr & spec,
        llama_context * draft, const common_params & params, const llama_tokens & tokens,
        llama_tokens * proposals = nullptr) {
    auto * target = init.context();
    llama_synchronize(target);
    llama_synchronize(draft);
    const auto pos = llama_memory_seq_pos_max(llama_get_memory(target), 0);
    std::vector<uint8_t> carry;
    if (!common_speculative_get_state(spec.get(), 0, carry) || carry.empty() || pos < 0) {
        LOG_ERR("carry: no valid MTP state after prefill\n");
        return false;
    }
    int rejected = 0;
    for (int fault = 0; fault < 8; ++fault) {
        auto invalid = carry;
        if (fault == 0) {
            invalid[0] ^= 0xff;
        } else if (fault == 1) {
            invalid.pop_back();
        } else if (fault == 3) {
            const float value = std::numeric_limits<float>::quiet_NaN();
            std::memcpy(invalid.data() + invalid.size() - sizeof(value), &value, sizeof(value));
        } else if (fault == 4) {
            invalid[sizeof(uint32_t)] ^= 1;
        } else if (fault == 5) {
            const uint32_t value = std::numeric_limits<uint32_t>::max();
            std::memcpy(invalid.data() + 2 * sizeof(uint32_t), &value, sizeof(value));
        } else if (fault == 6) {
            const uint32_t value = pos + 2;
            std::memcpy(invalid.data() + 3 * sizeof(uint32_t), &value, sizeof(value));
        } else if (fault == 7) {
            invalid.clear();
        }
        if (common_speculative_set_state(spec.get(), 0, invalid, fault == 2 ? pos + 1 : fault == 5 ? -1 : pos)) {
            LOG_ERR("carry: invalid state was accepted\n");
            return false;
        }
        ++rejected;
        std::vector<uint8_t> after;
        if (!common_speculative_get_state(spec.get(), 0, after) || after != carry) {
            LOG_ERR("carry: failed import changed the valid state\n");
            return false;
        }
    }
    if (common_speculative_set_state(spec.get(), -1, carry, pos) ||
            common_speculative_set_state(spec.get(), 1, carry, pos)) {
        LOG_ERR("carry: invalid sequence was accepted\n");
        return false;
    }
    rejected += 2;
    std::vector<uint8_t> empty_test{1};
    if (!common_speculative_set_state(spec.get(), 0, {}) ||
            common_speculative_get_state(spec.get(), 0, empty_test) || !empty_test.empty() ||
            common_speculative_is_ready(spec.get(), 0, pos + 1) ||
            !common_speculative_set_state(spec.get(), 0, carry, pos) ||
            !common_speculative_is_ready(spec.get(), 0, pos + 1)) {
        LOG_ERR("carry: explicit empty reset failed\n");
        return false;
    }

    std::vector<uint8_t> kv(llama_state_seq_get_size(draft, 0));
    if (kv.empty() || llama_state_seq_get_data(draft, kv.data(), kv.size(), 0) != kv.size()) {
        return false;
    }
    const auto next = common_sampler_sample(init.sampler(0), target, -1);
    const auto propose = [&]() {
        llama_tokens result;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.pos0 = pos + 1;
        dp.id_last = next;
        dp.prompt = &tokens;
        dp.result = &result;
        common_speculative_draft(spec.get());
        dp.prompt = nullptr;
        dp.result = nullptr;
        dp.drafting = false;
        llama_synchronize(draft);
        return result;
    };
    const auto restore_kv = [&]() {
        return llama_memory_seq_rm(llama_get_memory(draft), 0, -1, -1) &&
                llama_state_seq_set_data(draft, kv.data(), kv.size(), 0) == kv.size();
    };
    const auto control = propose();
    if (control.empty()) {
        return false;
    }
    spec.reset();
    if (!restore_kv()) {
        return false;
    }
    auto spec_params = params.speculative;
    spec.reset(common_speculative_init(spec_params, 1));
    if (!spec) {
        return false;
    }
    std::vector<uint8_t> fresh{1};
    if (common_speculative_get_state(spec.get(), 0, fresh) || !fresh.empty() ||
            !common_speculative_set_state(spec.get(), 0, carry, pos) ||
            !common_speculative_get_state(spec.get(), 0, fresh) || fresh != carry) {
        LOG_ERR("carry: state did not survive speculation teardown/recreation\n");
        return false;
    }
    const auto restored = propose();
    if (restored != control || !restore_kv() || !common_speculative_set_state(spec.get(), 0, carry, pos)) {
        LOG_ERR("carry: restored draft differs from cold control\n");
        return false;
    }
    if (proposals) {
        *proposals = restored;
    }
    LOG_INF("carry: PASS pos=%d host_bytes=%zu identical_drafts=%zu rejected_invalid_imports=%d\n",
            pos, carry.size(), restored.size(), rejected);
    return true;
}

static bool test_bootstrap_seed(common_init_result & init, common_speculative * spec, llama_context * draft,
        const llama_batch & batch, const llama_tokens & tokens) {
    auto * target = init.context();
    const auto decode_id = llama_get_nextn_decode_id(target);
    std::vector<uint8_t> before(llama_state_seq_get_size(target, 0));
    if (!decode_id || !llama_matches_nextn_decode(target, decode_id, batch) ||
            llama_state_seq_get_data(target, before.data(), before.size(), 0) != before.size() ||
            !common_speculative_bootstrap(spec, batch, decode_id)) {
        return false;
    }
    const llama_pos next_pos = batch.pos[batch.n_tokens - 1] + 1;
    if (!common_speculative_is_ready(spec, 0, next_pos) || common_speculative_is_ready(spec, 0, next_pos + 1)) {
        LOG_ERR("bootstrap diagnostics: initial readiness mismatch next_pos=%d\n", next_pos);
        return false;
    }
    std::vector<uint8_t> carry;
    if (!common_speculative_get_state(spec, 0, carry)) { return false; }
    int rejected = 0;
    for (int fault = 0; fault < 16; ++fault) {
        auto invalid = batch;
        auto id = decode_id;
        std::vector<llama_token> ids(batch.token, batch.token + batch.n_tokens);
        std::vector<llama_pos> positions(batch.pos, batch.pos + batch.n_tokens);
        std::vector<int32_t> counts(batch.n_tokens, 1);
        llama_seq_id wrong_seq = 1;
        std::vector<llama_seq_id *> sequences(batch.seq_id, batch.seq_id + batch.n_tokens);
        float dummy = 0;
        invalid.token = ids.data(); invalid.pos = positions.data();
        invalid.n_seq_id = counts.data(); invalid.seq_id = sequences.data();
        switch (fault) {
            case 0: invalid.n_tokens = 0; break;
            case 1: invalid.token = nullptr; break;
            case 2: invalid.embd = &dummy; break;
            case 3: invalid.pos = nullptr; break;
            case 4: invalid.n_seq_id = nullptr; break;
            case 5: invalid.seq_id = nullptr; break;
            case 6: counts[0] = 2; break;
            case 7: sequences[0] = &wrong_seq; break;
            case 8: positions[0] = -1; break;
            case 9: positions.back() = std::numeric_limits<llama_pos>::max(); break;
            case 10: ++positions.back(); break;
            case 11: ids[0] = (ids[0] + 1) % llama_vocab_n_tokens(llama_model_get_vocab(init.model())); break;
            case 12: id = 0; break;
            case 13: id = decode_id + 1; break;
            case 14: invalid.n_tokens = llama_n_ubatch(target) + 1; break;
            case 15: sequences[0] = nullptr; break;
        }
        std::vector<uint8_t> after;
        if (common_speculative_bootstrap(spec, invalid, id) ||
                !common_speculative_get_state(spec, 0, after) || after != carry ||
                llama_memory_seq_pos_max(llama_get_memory(draft), 0) != -1) {
            LOG_ERR("bootstrap diagnostics: rejected-input check failed at %d\n", fault);
            return false;
        }
        ++rejected;
    }
    const int32_t last = batch.n_tokens - 1;
    std::vector<float> device_row(llama_model_n_embd_out(init.model()));
    const bool on_device = llama_get_embeddings_nextn_rows(target, last, 1, device_row.data());
    float * row = on_device ? device_row.data() : llama_get_embeddings_nextn_ith(target, last);
    if (!row || carry.size() != 4*sizeof(uint32_t) + device_row.size()*sizeof(float) ||
            std::memcmp(carry.data() + 4*sizeof(uint32_t), row, device_row.size()*sizeof(float)) != 0) {
        LOG_ERR("bootstrap: carry differs from the decoded target row\n");
        return false;
    }
    const float real_value = row[0];
    row[0] = std::numeric_limits<float>::quiet_NaN();
    if (on_device && !llama_set_embeddings_nextn_rows(target, last, 1, row)) { return false; }
    const bool accepted_nan = common_speculative_bootstrap(spec, batch, decode_id);
    row[0] = real_value;
    if (on_device && !llama_set_embeddings_nextn_rows(target, last, 1, row)) { return false; }
    if (accepted_nan) { return false; }
    ++rejected;
    std::vector<uint8_t> unchanged;
    if (common_speculative_process(spec, batch) ||
            !common_speculative_get_state(spec, 0, unchanged) || unchanged != carry ||
            llama_memory_seq_pos_max(llama_get_memory(draft), 0) != -1) {
        LOG_ERR("bootstrap diagnostics: stale process carry was not rejected without mutation\n");
        return false;
    }
    auto & dp = common_speculative_get_draft_params(spec, 0);
    llama_tokens proposals;
    dp.drafting = true; dp.pos0 = next_pos + 1;
    dp.id_last = common_sampler_sample(init.sampler(0), target, -1);
    dp.prompt = &tokens; dp.result = &proposals;
    if (common_speculative_draft(spec) || !proposals.empty() ||
            llama_memory_seq_pos_max(llama_get_memory(draft), 0) != -1) {
        LOG_ERR("bootstrap diagnostics: wrong-pos draft guard failed\n");
        return false;
    }
    dp.pos0 = next_pos;
    dp.drafting = true;
    if (!common_speculative_draft(spec)) {
        LOG_ERR("bootstrap diagnostics: valid draft after bootstrap rejected\n");
        return false;
    }
    dp.drafting = false; dp.prompt = nullptr; dp.result = nullptr;
    const auto dirty_pos = llama_memory_seq_pos_max(llama_get_memory(draft), 0);
    if (dirty_pos < next_pos || !common_speculative_bootstrap(spec, batch, decode_id) ||
            llama_memory_seq_pos_max(llama_get_memory(draft), 0) != -1) {
        LOG_ERR("bootstrap diagnostics: dirty draft clear failed dirty_pos=%d next_pos=%d\n", dirty_pos, next_pos);
        return false;
    }
    std::vector<uint8_t> after(before.size());
    if (llama_state_seq_get_data(target, after.data(), after.size(), 0) != after.size() || after != before) {
        LOG_ERR("bootstrap diagnostics: target bytes changed\n");
        return false;
    }
    LOG_INF("bootstrap diagnostics: rejected_inputs=%d wrong_draft_pos_rejected=1 stale_process_rejected=1 dirty_draft_pos=%d cleared=1 target_bytes_unchanged=%zu replay_batch_tokens=%d\n",
            rejected, dirty_pos, before.size(), batch.n_tokens);
    return true;
}

// Run after comparing the response, so this deliberately extra diagnostic decode
// is not mistaken for prefill/reuse of that request.
static bool test_bootstrap_stale_import(common_init_result & init, common_speculative * spec) {
    auto * target = init.context();
    const auto previous_id = llama_get_nextn_decode_id(target);
    llama_batch_ptr batch(1, 0, 1);
    const auto pos = llama_memory_seq_pos_max(llama_get_memory(target), 0) + 1;
    common_batch_add(batch.get(), common_sampler_sample(init.sampler(0), target, -1), pos, {0}, true);
    if (llama_decode(target, batch.get())) { return false; }
    const auto id = llama_get_nextn_decode_id(target);
    if (!id || id <= previous_id || !llama_matches_nextn_decode(target, id, batch.get())) { return false; }
    std::vector<uint8_t> state(llama_state_seq_get_size(target, 0));
    if (llama_state_seq_get_data(target, state.data(), state.size(), 0) != state.size() ||
            !llama_memory_seq_rm(llama_get_memory(target), 0, -1, -1) ||
            llama_state_seq_set_data(target, state.data(), state.size(), 0) != state.size() ||
            llama_get_nextn_decode_id(target) != 0 || llama_matches_nextn_decode(target, id, batch.get()) ||
            common_speculative_bootstrap(spec, batch.get(), id)) {
        LOG_ERR("bootstrap diagnostics: restore left an apparently fresh hidden row\n");
        return false;
    }
    LOG_INF("bootstrap diagnostics: post-response_target_decodes=1 stale_id_after_restore_rejected=1 last_real_id=%llu\n",
            (unsigned long long) id);
    return true;
}

// Use the server's sampler verifier, including partial acceptance and carry alignment.
// Full host rollback is the control; the multi-token case also exercises native RS truncation.
static bool test_mtp_verified_generation(common_init_result & init, common_speculative * spec,
        llama_context * draft, const common_params & params, llama_tokens history,
        llama_tokens & generated, size_t & proposed, size_t & accepted, size_t & useful,
        const llama_tokens * rollback_control = nullptr) {
    auto * target = init.context();
    auto * sampler = init.sampler(0);
    const auto initial_min = llama_memory_seq_pos_min(llama_get_memory(draft), 0);
    const auto expected_min = initial_min < 0 ? (llama_pos) history.size() : initial_min;
    size_t injected = 0;
    size_t partial_rollbacks = 0;
    int next_logits = -1;
    llama_batch_ptr batch(params.n_batch, 0, 1);
    while (generated.size() < (size_t) params.n_predict) {
        const int pos = (int) history.size();
        const auto next = common_sampler_sample(sampler, target, next_logits);
        common_sampler_accept(sampler, next, true);
        common_sampler_ptr sampler_before(common_sampler_clone(sampler));
        std::vector<uint8_t> target_before(rollback_control ? 0 : llama_state_seq_get_size(target, 0));
        std::vector<uint8_t> draft_before(rollback_control ? 0 : llama_state_seq_get_size(draft, 0));
        std::vector<uint8_t> carry_before;
        if (!rollback_control && (llama_state_seq_get_data(target, target_before.data(), target_before.size(), 0) != target_before.size() ||
                llama_state_seq_get_data(draft, draft_before.data(), draft_before.size(), 0) != draft_before.size() ||
                !common_speculative_get_state(spec, 0, carry_before))) {
            return false;
        }
        llama_tokens proposals;
        auto & dp = common_speculative_get_draft_params(spec, 0);
        const int remaining = params.n_predict - (int) generated.size();
        if (remaining > 1) {
            dp.drafting = true;
            dp.pos0 = pos;
            dp.n_max = remaining - 1;
            dp.id_last = next;
            dp.prompt = &history;
            dp.result = &proposals;
            if (!common_speculative_draft(spec)) { return false; }
            dp.prompt = nullptr;
            dp.result = nullptr;
            dp.drafting = false;
            // No earlier draft KV exists after bootstrap; it must stay absent.
            if (llama_memory_seq_pos_min(llama_get_memory(draft), 0) != expected_min) {
                return false;
            }
        }
        if (rollback_control && !injected && remaining >= 3 && !proposals.empty()) {
            // A deterministic verifier fault, NOT evidence of natural MTP acceptance:
            // use one known-correct cold-control token followed by a known-wrong one.
            proposals = {rollback_control->at(generated.size() + 1),
                (rollback_control->at(generated.size() + 2) + 1) % llama_vocab_n_tokens(llama_model_get_vocab(init.model()))};
            ++injected;
        }
        proposed += proposals.size();
        if (!llama_memory_seq_rm(llama_get_memory(draft), 0, pos, -1)) {
            return false;
        }
        common_batch_clear(batch.get());
        common_batch_add(batch.get(), next, pos, {0}, true);
        for (size_t j = 0; j < proposals.size(); ++j) {
            common_batch_add(batch.get(), proposals[j], pos + 1 + j, {0}, true);
        }
        if (llama_decode(target, batch.get()) || !common_speculative_process(spec, batch.get())) {
            return false;
        }
        const auto verified = common_sampler_sample_and_accept_n(sampler, target, proposals);
        const size_t n_accepted = verified.size() - 1;
        common_speculative_accept(spec, 0, n_accepted);
        // The bonus token is sampled again from the committed last row next iteration.
        common_sampler_copy(sampler_before.get(), sampler);
        next_logits = -1;
        if (n_accepted < proposals.size()) {
            if (rollback_control) {
                const auto begin = pos + (llama_pos) n_accepted + 1;
                if (proposals.size() - n_accepted > llama_n_rs_seq(target) ||
                        !llama_memory_seq_rm(llama_get_memory(target), 0, begin, -1) ||
                        !llama_memory_seq_rm(llama_get_memory(draft), 0, begin, -1)) {
                    LOG_ERR("bootstrap diagnostics: native RS rollback failed\n");
                    return false;
                }
                next_logits = (int) n_accepted;
                partial_rollbacks += n_accepted > 0;
            } else {
                if (!llama_memory_seq_rm(llama_get_memory(target), 0, -1, -1) ||
                    !llama_memory_seq_rm(llama_get_memory(draft), 0, -1, -1) ||
                    llama_state_seq_set_data(target, target_before.data(), target_before.size(), 0) != target_before.size() ||
                    llama_state_seq_set_data(draft, draft_before.data(), draft_before.size(), 0) != draft_before.size() ||
                    !common_speculative_set_state(spec, 0, carry_before, pos - 1)) {
                    return false;
                }
                batch.get().n_tokens = (int) n_accepted + 1;
                if (llama_decode(target, batch.get()) || !common_speculative_process(spec, batch.get())) {
                    return false;
                }
                common_speculative_accept(spec, 0, n_accepted);
            }
        }
        generated.push_back(next);
        history.push_back(next);
        for (size_t j = 0; j < n_accepted; ++j) {
            generated.push_back(verified[j]);
            history.push_back(verified[j]);
            common_sampler_accept(sampler, verified[j], true);
            useful += !llama_vocab_is_eog(llama_model_get_vocab(init.model()), verified[j]);
        }
        accepted += n_accepted;
        std::vector<uint8_t> aligned;
        if (!common_speculative_get_state(spec, 0, aligned) ||
                !common_speculative_set_state(spec, 0, aligned, (llama_pos) history.size() - 1) ||
                llama_memory_seq_pos_max(llama_get_memory(target), 0) != (llama_pos) history.size() - 1 ||
                llama_memory_seq_pos_max(llama_get_memory(draft), 0) != (llama_pos) history.size() - 1 ||
                llama_memory_seq_pos_min(llama_get_memory(draft), 0) != expected_min) {
            return false;
        }
    }
    if (rollback_control) {
        LOG_INF("bootstrap diagnostics: synthetic_verifier_faults=%zu strictly_partial_native_rollbacks=%zu\n",
                injected, partial_rollbacks);
        if (!injected || !partial_rollbacks) { return false; }
    }
    return true;
}

static bool test_context_lifecycle(common_params params, bool mtp, bool fail_prepare, bool check_carry,
        bool check_cache, bool check_bootstrap, int replay_tokens) {
    if (params.n_ctx <= 0 || params.n_ctx > std::numeric_limits<int32_t>::max() / 2 ||
            params.n_parallel != 1 || params.kv_paged || params.n_predict <= 0 ||
            replay_tokens < 1 || (replay_tokens > 1 && params.n_predict < 3)) {
        LOG_ERR("lifecycle: requires an explicit context, one slot, non-paged KV and positive output\n");
        return false;
    }
    params.fit_params = false;
    params.sampling.temp = 0.0f;
    params.speculative.types = mtp ? std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_DRAFT_MTP}
                                  : std::vector<common_speculative_type>{};
    if (mtp) {
        params.ctx_size_mtp = params.n_ctx;
        params.mtp_max_tokens = params.n_ctx;
        if (!common_context_adaptive_normalize(params).empty() || !params.split_mtp_weights) {
            LOG_ERR("lifecycle: adaptive ownership normalization failed\n");
            return false;
        }
    } else {
        params.split_mtp_weights = false;
    }
    params.speculative.draft.n_max = 2;
    params.speculative.draft.n_min = 0;
    params.speculative.draft.p_min = 0.0f;
    params.n_outputs_max = params.n_batch;
    params.n_outputs_max_per_seq = params.n_batch;

    const std::string missing_cvec = params.model.path + ".lifecycle-missing-cvec";
    if (std::filesystem::exists(missing_cvec)) {
        LOG_ERR("lifecycle: negative-test path unexpectedly exists\n");
        return false;
    }
    if (fail_prepare) {
        params.control_vectors = {{1.0f, missing_cvec}};
    }
    auto init = common_init_from_params(params);
    auto * model = init->model();
    if (fail_prepare) {
        const bool ok = model && !init->context() && !init->sampler(0);
        LOG_INF("lifecycle: failed initial preparation retained model and cleared context/samplers: %s\n", ok ? "PASS" : "FAIL");
        return ok;
    }
    if (!model || !init->context()) {
        return false;
    }
    std::vector<weight_binding> main_weights;
    std::vector<weight_binding> mtp_weights;
    uint64_t main_hash = 0;
    uint64_t mtp_hash = 0;
    const auto initial_weights = llama_model_mtp_weights_get_info(model);
    if (mtp) {
        std::vector<std::string> prefixes;
        const int32_t first_head = llama_model_n_layer(model);
        const int32_t last_head = first_head + llama_model_n_layer_nextn(model);
        for (int32_t il = first_head; il < last_head; ++il) {
            prefixes.push_back("blk." + std::to_string(il) + ".");
        }
        std::set<ggml_backend_buffer_t> main_buffers;
        size_t mtp_bytes = 0;
        for (const auto & [name, tensor] : model->tensors_by_name) {
            const bool head = std::any_of(prefixes.begin(), prefixes.end(), [&](const auto & prefix) {
                return name.compare(0, prefix.size(), prefix) == 0;
            });
            weight_binding w{tensor, tensor->buffer, tensor->data, ggml_nbytes(tensor)};
            (head ? mtp_weights : main_weights).push_back(w);
            if (head) {
                mtp_bytes += w.bytes;
            } else {
                main_buffers.insert(w.buffer);
            }
        }
        if (!initial_weights.managed || !initial_weights.resident || initial_weights.model_load_count != 1 || initial_weights.mtp_reloads != 0 ||
                initial_weights.host_bytes != mtp_bytes || initial_weights.tensor_count != mtp_weights.size() || mtp_weights.empty()) {
            LOG_ERR("lifecycle: incomplete MTP ownership/backing\n");
            return false;
        }
        for (const auto & w : mtp_weights) {
            if (main_buffers.count(w.buffer)) {
                LOG_ERR("lifecycle: MTP and main weights share a buffer\n");
                return false;
            }
        }
        if (!weights_hash(main_weights, main_hash) || !weights_hash(mtp_weights, mtp_hash) ||
                mtp_hash != initial_weights.backing_hash) {
            LOG_ERR("lifecycle: initial MTP backing does not match loaded bytes\n");
            return false;
        }
    }
    const auto * vocab = llama_model_get_vocab(model);
    const bool no_vocab = llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE;
    char tokenizer_model[32] {};
    llama_model_meta_val_str(model, "tokenizer.ggml.model", tokenizer_model, sizeof(tokenizer_model));
    const bool structural_fixture = no_vocab || std::strcmp(tokenizer_model, "test") == 0;
    if (check_bootstrap && !structural_fixture) {
        // Same confidence threshold as the production profile; tiny random weights
        // exercise structure at p_min=0 without pretending to prove useful acceptance.
        params.speculative.draft.p_min = 0.8f;
    }
    // Generated architecture fixtures now carry the explicit "test" tokenizer.
    // An empty prompt supplies structural token IDs, just as the older NONE
    // vocabulary fixtures did; trained models retain the real tokenization path.
    auto tokens = no_vocab || (structural_fixture && params.prompt.empty())
        ? llama_tokens{1, 2, 3, 4} : common_tokenize(vocab, params.prompt, true);
    for (const auto token : tokens) {
        if (token < 0 || token >= llama_vocab_n_tokens(vocab)) {
            LOG_ERR("lifecycle: fixture prompt contains an invalid vocabulary ID\n");
            return false;
        }
    }
    if (tokens.empty() || tokens.size() + params.n_predict + 2 >= (size_t) params.n_ctx) {
        LOG_ERR("lifecycle: prompt/output does not fit the short experiment context\n");
        return false;
    }
    if (check_cache && tokens.size() <= (size_t) replay_tokens) {
        LOG_ERR("cache transfer: need a prefix plus a final token to replay\n");
        return false;
    }
    const auto biases = params.sampling.logit_bias.size();
    const auto eog_biases = params.sampling.logit_bias_eog.size();
    const auto n_ctx_train = llama_model_n_ctx_train(model);
    llama_tokens control;
    common_speculative_init_result_ptr draft_init;
    common_speculative_ptr spec;
    llama_context * retired_context = nullptr;
    std::vector<uint8_t> saved_target;
    std::vector<uint8_t> saved_long_target;
    std::vector<uint8_t> saved_draft;
    std::vector<uint8_t> saved_carry;
    int saved_prefix = 0;
    llama_pos saved_pos = -1;
    llama_tokens cold_mtp_drafts;
    const auto save_seq = [](llama_context * context, std::vector<uint8_t> & data) {
        llama_synchronize(context);
        data.resize(llama_state_seq_get_size(context, 0));
        return !data.empty() && llama_state_seq_get_data(context, data.data(), data.size(), 0) == data.size();
    };
    const auto restore_seq = [](llama_context * context, const std::vector<uint8_t> & data) {
        return llama_memory_seq_rm(llama_get_memory(context), 0, -1, -1) &&
                llama_state_seq_set_data(context, data.data(), data.size(), 0) == data.size();
    };

    for (int phase = 0; phase < 3; ++phase) {
        auto effective = params;
        const bool use_mtp = mtp && phase != 1;
        if (mtp && phase > 0) {
            if (phase == 1) {
                auto probe_params = common_context_params_to_llama(effective);
                probe_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                {
                    llama_context_ptr probe(llama_init_from_model(model, probe_params));
                    if (!probe) {
                        LOG_ERR("lifecycle: resident-head mirror probe failed\n");
                        return false;
                    }
                    llama_synchronize(probe.get());
                }
                if (!llama_model_mtp_weights_set_resident(model, false) ||
                        !llama_model_mtp_weights_set_resident(model, false) || !mtp_unbound(model, mtp_weights)) {
                    return false;
                }
                llama_context_ptr probe(llama_init_from_model(model, probe_params));
                if (probe || !mtp_unbound(model, mtp_weights) ||
                        llama_model_mtp_weights_get_info(model).mtp_gpu_upload_bytes != initial_weights.mtp_gpu_upload_bytes) {
                    LOG_ERR("lifecycle: absent MTP weights were used or implicitly reloaded\n");
                    return false;
                }
                for (auto fault : {llama_mtp_weights_fault::allocation, llama_mtp_weights_fault::upload}) {
                    if (llama_model_mtp_weights_set_resident(model, true, fault) || !mtp_unbound(model, mtp_weights) ||
                            !weights_bound(main_weights, true)) {
                        LOG_ERR("lifecycle: MTP failure did not clean up independently\n");
                        return false;
                    }
                }
            }
            if (!llama_model_mtp_weights_set_resident(model, true)) {
                return false;
            }
            const auto reloaded = llama_model_mtp_weights_get_info(model);
            if (!llama_model_mtp_weights_set_resident(model, true) ||
                    llama_model_mtp_weights_get_info(model).mtp_gpu_upload_bytes != reloaded.mtp_gpu_upload_bytes ||
                    llama_model_mtp_weights_get_info(model).mtp_reloads != reloaded.mtp_reloads) {
                LOG_ERR("lifecycle: repeated residency request uploaded weights again\n");
                return false;
            }
            uint64_t restored_hash;
            if (!weights_hash(mtp_weights, restored_hash) || restored_hash != mtp_hash) {
                LOG_ERR("lifecycle: reloaded MTP bytes differ from original\n");
                return false;
            }
            if (phase == 1 && (!llama_model_mtp_weights_set_resident(model, false) || !mtp_unbound(model, mtp_weights))) {
                return false;
            }
        }
        if (phase == 1) {
            effective.n_ctx *= 2;
            effective.speculative.types.clear();
            auto incompatible = effective;
            incompatible.split_mtp_weights = !params.split_mtp_weights;
            if (init->recreate_context(incompatible) || init->context() || init->sampler(0) || init->model() != model) {
                LOG_ERR("lifecycle: changed MTP weight ownership was accepted\n");
                return false;
            }
            incompatible = effective;
            ++incompatible.cpuparams.n_threads;
            if (init->recreate_context(incompatible) || init->context() || init->sampler(0) || init->model() != model) {
                LOG_ERR("lifecycle: invalid CPU parameters left a partial context\n");
                return false;
            }
            auto invalid = effective;
            invalid.speculative.draft.ctx_tgt = retired_context;
            if (init->recreate_context(invalid) || init->context()) {
                LOG_ERR("lifecycle: stale target alias was accepted\n");
                return false;
            }
            std::swap(invalid.speculative.draft.ctx_tgt, invalid.speculative.draft.ctx_dft);
            if (init->recreate_context(invalid) || init->context()) {
                LOG_ERR("lifecycle: stale draft alias was accepted\n");
                return false;
            }
            invalid = effective;
            // Force an ordinary quantized V cache. KVarN would override
            // this combination and enable FlashAttention during setup.
            invalid.kvarn = llama_kvarn_default_params();
            invalid.cache_kvarn_bits_k = invalid.cache_kvarn_bits_v = 0;
            invalid.cache_type_k = GGML_TYPE_F16;
            invalid.cache_type_v = GGML_TYPE_Q4_0;
            invalid.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            if (init->recreate_context(invalid) || init->context() || init->sampler(0) || init->model() != model) {
                LOG_ERR("lifecycle: failed context creation left partial state\n");
                return false;
            }
            invalid = effective;
            invalid.control_vectors = {{1.0f, missing_cvec}};
            if (init->recreate_context(invalid) || init->context() || init->sampler(0) || init->model() != model) {
                LOG_ERR("lifecycle: failed context preparation left partial state\n");
                return false;
            }
        }
        if (phase > 0 && !init->recreate_context(effective)) {
            return false;
        }
        auto * ctx = init->context();
        if (mtp) {
            const auto info = llama_model_mtp_weights_get_info(model);
            if (info.model_instance != initial_weights.model_instance || info.model_load_count != 1 ||
                    info.main_gpu_upload_bytes != initial_weights.main_gpu_upload_bytes ||
                    info.mtp_reloads != (uint64_t) phase ||
                    info.resident != use_mtp || info.host_bytes != initial_weights.host_bytes ||
                    !weights_bound(main_weights, true)) {
                LOG_ERR("lifecycle: main weights or MTP residency changed incorrectly\n");
                return false;
            }
            LOG_INF("lifecycle: model_instance=%llu loads=%llu mtp_resident=%d mtp_bytes=%zu mtp_gpu_bytes=%zu host_bytes=%zu main_gpu_upload_bytes=%llu mtp_gpu_upload_bytes=%llu mtp_reloads=%llu\n",
                    (unsigned long long) info.model_instance, (unsigned long long) info.model_load_count, info.resident,
                    info.allocated_bytes, info.gpu_allocated_bytes, info.host_bytes,
                    (unsigned long long) info.main_gpu_upload_bytes, (unsigned long long) info.mtp_gpu_upload_bytes,
                    (unsigned long long) info.mtp_reloads);
        }
        if (llama_n_ctx(ctx) != (uint32_t) effective.n_ctx) {
            LOG_ERR("lifecycle: effective context %u differs from requested %d\n", llama_n_ctx(ctx), effective.n_ctx);
            return false;
        }
        if (init->model() != model || llama_get_model(ctx) != model ||
                llama_model_n_ctx_train(model) != n_ctx_train ||
                effective.sampling.logit_bias.size() != biases ||
                effective.sampling.logit_bias_eog.size() != eog_biases) {
            LOG_ERR("lifecycle: model identity, training context or biases changed\n");
            return false;
        }
        if (init->recreate_context(effective) || init->context() != ctx) {
            LOG_ERR("lifecycle: creation with a live context must fail without replacing it\n");
            return false;
        }
        if (use_mtp) {
            auto draft_params = common_base_params_to_speculative(effective);
            draft_init = common_speculative_init_from_params(draft_params, model, ctx);
            if (!draft_init->context() || draft_init->model() ||
                    llama_get_model(draft_init->context()) != model) {
                LOG_ERR("lifecycle: embedded MTP must use the same model\n");
                return false;
            }
            effective.speculative.draft.ctx_tgt = ctx;
            effective.speculative.draft.ctx_dft = draft_init->context();
            spec.reset(common_speculative_init(effective.speculative, 1));
            if (!spec) {
                return false;
            }
        }

        llama_batch_ptr batch(effective.n_batch, 0, 1);
        int n_past = 0;
        int prefill_evaluated = 0;
        if (check_cache && phase > 0 && !(check_bootstrap && phase == 1)) {
            const auto & target_state = phase == 2 ? saved_long_target : saved_target;
            if (saved_prefix <= 0 || saved_pos != saved_prefix - 1 ||
                    target_state.empty() || !restore_seq(ctx, target_state) ||
                    llama_memory_seq_pos_max(llama_get_memory(ctx), 0) != saved_pos) {
                LOG_ERR("cache transfer: target restore failed after context replacement\n");
                return false;
            }
            if (phase == 1 && !save_seq(ctx, saved_long_target)) {
                LOG_ERR("cache transfer: could not serialize the restored long target\n");
                return false;
            }
            if (use_mtp && !check_bootstrap && (!restore_seq(draft_init->context(), saved_draft) ||
                    !common_speculative_set_state(spec.get(), 0, saved_carry, saved_pos))) {
                LOG_ERR("cache transfer: draft/carry restore failed after context replacement\n");
                return false;
            }
            n_past = saved_prefix;
        }
        while (n_past < (int) tokens.size()) {
            common_batch_clear(batch.get());
            int end = std::min<int>(tokens.size(), n_past + llama_n_ubatch(ctx));
            const bool save_prefix = check_cache && ((phase == 0 && saved_target.empty()) ||
                    (check_bootstrap && phase == 1 && saved_long_target.empty()));
            if (save_prefix && n_past < (int) tokens.size() - replay_tokens) {
                end = std::min<int>(end, tokens.size() - replay_tokens);
            }
            for (int pos = n_past; pos < end; ++pos) {
                common_batch_add(batch.get(), tokens[pos], pos, {0}, true);
            }
            if (llama_decode(ctx, batch.get())) {
                return false;
            }
            if (spec) {
                if (check_bootstrap && phase == 2) {
                    if (batch.get().n_tokens != replay_tokens ||
                            !test_bootstrap_seed(*init, spec.get(), draft_init->context(), batch.get(), tokens) ||
                            llama_memory_seq_pos_max(llama_get_memory(ctx), 0) != end - 1) {
                        LOG_ERR("bootstrap: seed/identity/guard diagnostics failed\n");
                        return false;
                    }
                } else if (!common_speculative_process(spec.get(), batch.get())) {
                    return false;
                }
            }
            prefill_evaluated += end - n_past;
            n_past = end;
            if (check_cache && phase == 0 && saved_target.empty() && n_past == (int) tokens.size() - replay_tokens) {
                saved_prefix = n_past;
                saved_pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
                if (!save_seq(ctx, saved_target) || !save_seq(draft_init->context(), saved_draft) ||
                        !common_speculative_get_state(spec.get(), 0, saved_carry) || saved_pos != saved_prefix - 1) {
                    LOG_ERR("cache transfer: failed to capture a complete aligned host snapshot\n");
                    return false;
                }
                LOG_INF("cache transfer: saved prefix=%d pos=%d target_bytes=%zu draft_bytes=%zu carry_bytes=%zu\n",
                        saved_prefix, saved_pos, saved_target.size(), saved_draft.size(), saved_carry.size());
            }
            if (check_bootstrap && phase == 1 && saved_long_target.empty() && n_past == (int) tokens.size() - replay_tokens) {
                if (!save_seq(ctx, saved_long_target)) {
                    return false;
                }
                LOG_INF("bootstrap: saved NEW long-computed target prefix=%d bytes=%zu; no draft or carry\n",
                        n_past, saved_long_target.size());
            }
        }
        if (check_cache) {
            const int expected = phase == 0 || (check_bootstrap && phase == 1) ? (int) tokens.size() : replay_tokens;
            if (prefill_evaluated != expected) {
                LOG_ERR("cache transfer: unexpected prefill count %d, expected %d\n", prefill_evaluated, expected);
                return false;
            }
            LOG_INF("cache transfer: phase=%d restored_prefix=%d evaluated_prompt_tokens=%d\n",
                    phase, phase == 0 || (check_bootstrap && phase == 1) ? 0 : saved_prefix, prefill_evaluated);
        }
        if (spec) {
            common_speculative_begin(spec.get(), 0, tokens);
            if (check_carry) {
                llama_tokens proposals;
                if (!test_mtp_carry(*init, spec, draft_init->context(), effective, tokens, &proposals)) {
                    return false;
                }
                if (check_cache && !check_bootstrap) {
                    if (phase == 0) {
                        cold_mtp_drafts = proposals;
                    } else if (proposals != cold_mtp_drafts) {
                        LOG_ERR("cache transfer: restored MTP drafts differ from the cold short profile\n");
                        return false;
                    }
                }
            }
        }
        llama_tokens generated;
        llama_tokens history = tokens;
        size_t proposals = 0;
        size_t accepted = 0;
        size_t useful = 0;
        if (check_bootstrap && spec && !test_mtp_verified_generation(*init, spec.get(), draft_init->context(),
                effective, history, generated, proposals, accepted, useful,
                phase == 2 && replay_tokens > 1 ? &control : nullptr)) {
            LOG_ERR("bootstrap: target verification or rollback failed\n");
            return false;
        }
        for (int i = 0; !(check_bootstrap && spec) && i < effective.n_predict; ++i) {
            auto * sampler = init->sampler(0);
            const auto token = common_sampler_sample(sampler, ctx, -1);
            common_sampler_accept(sampler, token, true);
            generated.push_back(token);
            if (spec) {
                llama_tokens draft;
                auto & dp = common_speculative_get_draft_params(spec.get(), 0);
                dp.drafting = true;
                dp.pos0 = n_past;
                dp.id_last = token;
                dp.prompt = &history;
                dp.result = &draft;
                common_speculative_draft(spec.get());
                proposals += draft.size();
                // Exercise rejection/catch-up; the target produces the deterministic control.
                if (!llama_memory_seq_rm(llama_get_memory(draft_init->context()), 0, n_past, -1)) {
                    return false;
                }
                dp.prompt = nullptr;
                dp.result = nullptr;
            }
            common_batch_clear(batch.get());
            common_batch_add(batch.get(), token, n_past++, {0}, true);
            if (llama_decode(ctx, batch.get()) ||
                    (spec && !common_speculative_process(spec.get(), batch.get()))) {
                return false;
            }
            if (spec) {
                common_speculative_accept(spec.get(), 0, 0);
            }
            history.push_back(token);
        }
        if (use_mtp && proposals == 0) {
            LOG_ERR("lifecycle: no real MTP proposals\n");
            return false;
        }
        if (check_bootstrap && spec) {
            LOG_INF("bootstrap: phase=%d p_min=%.2f proposed=%zu accepted=%zu accepted_non_eog=%zu verifier=%s\n",
                    phase, effective.speculative.draft.p_min, proposals, accepted, useful,
                    phase == 2 && replay_tokens > 1 ? "synthetic-partial-fault" : "natural");
            if (phase == 2 && replay_tokens == 1 && !structural_fixture && useful == 0) {
                LOG_ERR("bootstrap: no useful acceptance with a real trained model\n");
                return false;
            }
        }
        if (phase == 0) {
            control = generated;
        } else if (generated != control) {
            LOG_ERR("lifecycle: deterministic output differs across profiles\n");
            return false;
        }
        LOG_INF("lifecycle: phase=%d model=%p ctx=%u mtp=%d proposals=%zu tokens=%zu text=", phase,
                (void *) model, llama_n_ctx(ctx), use_mtp, proposals, generated.size());
        for (const auto token : generated) {
            if (no_vocab) {
                LOG(" %d", token);
            } else {
                LOG("%s", common_token_to_piece(vocab, token).c_str());
            }
        }
        LOG("\n");
        if (check_bootstrap && phase == 2 && !test_bootstrap_stale_import(*init, spec.get())) {
            return false;
        }
        llama_synchronize(ctx);
        if (draft_init) {
            llama_synchronize(draft_init->context());
        }
        spec.reset();
        draft_init.reset();
        effective.speculative.draft.ctx_tgt = nullptr;
        effective.speculative.draft.ctx_dft = nullptr;
        retired_context = ctx;
        init->release_context();
        init->release_context();
        if (init->context() || init->sampler(0) || init->model() != model) {
            LOG_ERR("lifecycle: context/samplers not released or model replaced\n");
            return false;
        }
    }
    if (mtp) {
        uint64_t final_hash;
        if (!weights_hash(main_weights, final_hash) || final_hash != main_hash) {
            LOG_ERR("lifecycle: main weight bytes changed\n");
            return false;
        }
        LOG_INF("lifecycle: main_hash=%llu mtp_hash=%llu\n", (unsigned long long) main_hash, (unsigned long long) mtp_hash);
    }
    LOG_INF("lifecycle: PASS (one model; short/long/short; %s)\n", mtp ? "MTP weights evicted and restored" : "target-only fixture");
    return true;
}

static void print_usage(int /* argc */, char ** argv) {
    LOG("\nexample usage:\n");
    LOG("\n  %s -m your_model.gguf\n", argv[0]);
    LOG("\n  %s --models tests/test-models\n", argv[0]);
    LOG("\n  %s -m your_model.gguf -lv 5\n", argv[0]);
    LOG("\n");
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.prompt = "";
    params.n_batch = 100;
    params.out_file = "dump_state_" + std::to_string(
#ifdef _WIN32
        _getpid()
#else
        getpid()
#endif
    ) + ".bin";
    params.sampling.seed = 1234;

    common_init();

    // extract our own --models DIR option before handing the rest to the common arg parser
    std::string models_dir;
    std::string lifecycle;
    std::vector<char *> filtered_argv;
    filtered_argv.push_back(argv[0]);
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--context-lifecycle") == 0) {
            if (++i >= argc || (strcmp(argv[i], "mtp") != 0 && strcmp(argv[i], "mtp-state") != 0 && strcmp(argv[i], "mtp-cache") != 0 && strcmp(argv[i], "mtp-bootstrap") != 0 && strcmp(argv[i], "mtp-bootstrap-multi") != 0 && strcmp(argv[i], "target") != 0 && strcmp(argv[i], "prepare-failure") != 0)) {
                LOG_ERR("--context-lifecycle requires mtp, mtp-state, mtp-cache, mtp-bootstrap, mtp-bootstrap-multi, target or prepare-failure\n");
                return 1;
            }
            lifecycle = argv[i];
        } else if (strcmp(argv[i], "--models") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --models requires a directory argument\n", __func__);
                return 1;
            }
            models_dir = argv[i + 1];
            i++;
        } else {
            filtered_argv.push_back(argv[i]);
        }
    }
    filtered_argv.push_back(nullptr);
    const int fargc = (int)filtered_argv.size() - 1;

    // in --models mode there is no single model; set a placeholder so the common parser's
    // "--model is required" check passes (each model is set individually inside the loop)
    if (!models_dir.empty()) {
        params.model.path = models_dir;
    }

    if (!common_params_parse(fargc, filtered_argv.data(), params, LLAMA_EXAMPLE_COMMON, print_usage)) {
        return 1;
    }

    if (params.n_parallel == 1) {
        LOG_TRC("%s: n_parallel == 1, enabling unified kv cache\n", __func__);
        params.kv_unified = true;
    }

    if (params.n_predict < 0) {
        params.n_predict = 16;
    }

    llama_backend_init();

    if (!lifecycle.empty()) {
        if (!models_dir.empty()) {
            LOG_ERR("--context-lifecycle cannot be combined with --models\n");
            return 1;
        }
        return test_context_lifecycle(params, lifecycle == "mtp" || lifecycle == "mtp-state" || lifecycle == "mtp-cache" || lifecycle == "mtp-bootstrap" || lifecycle == "mtp-bootstrap-multi",
                lifecycle == "prepare-failure", lifecycle == "mtp-state" || lifecycle == "mtp-cache",
                lifecycle == "mtp-cache" || lifecycle == "mtp-bootstrap" || lifecycle == "mtp-bootstrap-multi",
                lifecycle == "mtp-bootstrap" || lifecycle == "mtp-bootstrap-multi",
                lifecycle == "mtp-bootstrap-multi" ? 2 : 1) ? 0 : 1;
    }

    if (!models_dir.empty()) {
        // run the suite over every dummy model in the directory
        if (!std::filesystem::exists(models_dir) || !std::filesystem::is_directory(models_dir)) {
            LOG_ERR("%s: models directory '%s' does not exist\n", __func__, models_dir.c_str());
            return 1;
        }

        std::vector<std::string> models;
        for (const auto & entry : std::filesystem::directory_iterator(models_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                models.push_back(entry.path().string());
            }
        }
        std::sort(models.begin(), models.end());

        if (models.empty()) {
            LOG_ERR("%s: no .gguf models found in '%s'\n", __func__, models_dir.c_str());
            return 1;
        }

        auto col_width = [](const char * name) { return (int) std::max(strlen(name), (size_t) 4); };

        size_t name_width = 5; // "Model"
        for (const auto & model_path : models) {
            name_width = std::max(name_width, std::filesystem::path(model_path).filename().string().size());
        }

        // silence everything but the table itself (LOG has verbosity LOG_LEVEL_OUTPUT = 0)
        common_log_set_verbosity_thold(0);

        LOG("%-*s", (int) name_width, "Model");
        for (const auto & name : test_names) {
            LOG("  %-*s", col_width(name), name);
        }
        LOG("\n");
        common_log_flush(common_log_main());

        size_t n_pass = 0;
        size_t n_fail = 0;
        for (const auto & model_path : models) {
            const auto name = std::filesystem::path(model_path).filename().string();

            LOG("%-*s", (int) name_width, name.c_str());
            common_log_flush(common_log_main());

            const test_suite suite = run_save_load_tests_for_model(model_path, params);

            for (size_t i = 0; i < suite.results.size(); i++) {
                LOG("  %s%*s", test_status_str(suite.results[i]), col_width(test_names[i]) - 4, "");
            }
            LOG("\n");
            common_log_flush(common_log_main());

            if (suite.all_passed()) {
                n_pass++;
            } else {
                n_fail++;
            }
        }

        common_log_set_verbosity_thold(LOG_DEFAULT_LLAMA);
        common_log_flush(common_log_main());

        LOG_INF("%s: summary: %zu passed, %zu failed (of %zu)\n", __func__, n_pass, n_fail, models.size());

        return n_fail == 0 ? 0 : 1;
    }

    // single-model mode
    const test_suite suite = run_save_load_tests_for_model(params.model.path, params);
    const bool all_passed = suite.all_passed();
    if (all_passed) {
        LOG("\nAll tests passed.\n");
    }
    return all_passed ? 0 : 1;
}
