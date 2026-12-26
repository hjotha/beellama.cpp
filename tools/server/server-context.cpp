#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-adaptive-dm.h"
#include "server-common.h"
#include "../../src/llama-state-rollback.h"
#include "server-decision.h"
#include "server-direct-disk-policy.h"
#include "server-prefix-checkpoint-policy.h"
#include "server-http.h"
#include "server-loop-guard.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"
#include "server-gpu-power.h"
#include "server-model-identity.h"
#include "server-slot-budget.h"
#include "server-native-slot.h"
#include "server-native-ram-transaction.h"
#include "server-native-refs.h"
#include "server-native-rotation.h"
#include "ggml-remote-attn-trace.h"
#include "ggml-remote-attn.h"
#include "server-route-state.h"
#include "server-legacy-slot-classifier.h"
#include "server-slot-path-collision.h"
#include "server-snapshot-retention.h"
#if defined(LLAMA_F4_TEST_LOGIT_CAPTURE)
#include "f4-test-logit-capture.h"
#endif
#include "server-mixed-kv-handoff.h"
#include "server-rkva-ahead.h"
#include "src/llama-kv-mixed-handoff.h"
#include "src/llama-position-split.h"
#include "src/llama-context.h"
#include "src/llama-model.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "llama-remote-snapshot.h"
#include "src/llama-ext.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#define XXH_STATIC_LINKING_ONLY
#include "hash/xxhash/xxhash.h"
#include "base64.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fstream>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifndef _WIN32
#include <unistd.h> // getpid() for per-writer-unique temp filenames (cross-process atomicity)
#else
#include <process.h> // _getpid()
#define getpid _getpid
#endif

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

static int64_t dflash_trace_tick_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void dflash_trace(const char * stage, int64_t start_us, int64_t end_us, int n = 0) {
    static const bool enabled = std::getenv("DFLASH_XBOX_TRACE") != nullptr;
    if (enabled) {
        std::fprintf(stderr, "DFTRACE stage=%s start_us=%lld end_us=%lld n=%d\n",
                stage, (long long) start_us, (long long) end_us, n);
    }
}

// Opt-in, dense reference trajectory for offline shadow-suffix analysis. It
// includes cycles without an auxiliary launch and primary drafts with no
// proposal. Request + slot + absolute position must stay attached to token IDs;
// sparse SHADOWv2 observations alone cannot reconstruct a continuation.
static bool dflash_shadow_trace_enabled() {
    static const bool enabled = std::getenv("GGML_DFLASH_SHADOW_TRACE") != nullptr;
    return enabled;
}

static void dflash_shadow_trace(const json & event) {
    std::fprintf(stderr, "SHADOWTRACE %s\n", event.dump().c_str());
}

// Speculative-verification optimization toggles (item-scoped, opt-in via env so a
// single binary can be A/B benchmarked with each change isolated). Each reads its
// variable once; a value of "1"/"true"/"yes"/"on" enables the path.
static bool spec_opt_flag(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr) {
        return false;
    }
    return std::string(v) == "1" || std::string(v) == "true" ||
           std::string(v) == "yes" || std::string(v) == "on";
}

// Item 1: only snapshot the sampler / loop-guard state when a checkpoint restore
// is actually reachable for this verification pass.
static bool spec_opt_lazy_snapshot() {
    static const bool enabled = spec_opt_flag("SPEC_OPT_LAZY_SNAPSHOT");
    return enabled;
}

static bool server_reasoning_budget_state_is_reasoning(common_reasoning_budget_state state) {
    return state == REASONING_BUDGET_COUNTING ||
           state == REASONING_BUDGET_WAITING_UTF8 ||
           state == REASONING_BUDGET_FORCING;
}

static bool server_accept_info_is_reasoning(const common_sampler_accept_info & info) {
    return server_reasoning_budget_state_is_reasoning(info.reasoning_state_before) ||
           server_reasoning_budget_state_is_reasoning(info.reasoning_state_after);
}

static std::string router_state_dir_from_env() {
    const char * raw = std::getenv("LLAMA_SERVER_ROUTER_STATE_DIR");
    if (raw == nullptr || raw[0] == '\0') {
        return {};
    }
    const std::filesystem::path dir(raw);
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec) || ec) {
        return {};
    }
    std::string result = dir.string();
    if (!result.empty() && result.back() != std::filesystem::path::preferred_separator) {
        result += std::filesystem::path::preferred_separator;
    }
    return result;
}

static std::string server_loop_guard_reason_to_string(const server_loop_guard_result & result) {
    std::string reason = result.kind.empty() ? "unknown" : result.kind;
    if (result.period > 0) {
        reason += string_format(" period=%d", result.period);
    }
    if (result.coverage > 0) {
        reason += string_format(" coverage=%d", result.coverage);
    }
    if (result.score > 0.0f) {
        reason += string_format(" score=%.3f", (double) result.score);
    }
    return reason;
}

static const char * server_loop_guard_region_name(server_loop_guard_region region) {
    return region == SERVER_LOOP_REGION_REASONING ? "reasoning" : "visible";
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// Effective position-split boundary of the context `params` resolves to. The
// CLIs own P (preset/argument), but llama-context.cpp also accepts
// LLAMA_KV_POSITION_SPLIT_P when no value was requested, and the adaptive
// setup zeroes P for tiers below remote-attn-min-context; mirror both so the
// server-side MTP fallback uses the same boundary as the context that is
// actually bound. Same derivation as the F4 capture path.
static uint32_t server_effective_position_split_p(const common_params & params) {
    uint32_t p = common_context_params_to_llama(params).kv_position_split_p;
    if (p == 0) {
        const char * env_p = getenv("LLAMA_KV_POSITION_SPLIT_P");
        if (env_p && env_p[0] != '\0') {
            p = uint32_t(strtoul(env_p, nullptr, 10));
        }
    }
    return p;
}

// LLAMA_MTP_POSITION_SPLIT=1 (exact string) opts into the phase-1 MTP over
// position-split KV support: the verify batch must never cross P, and the
// crossing step decodes non-speculatively. Absent/any other value keeps the
// historical behavior untouched.
static bool server_mtp_position_split_enabled() {
    return llama_position_split::mtp_position_split_env_enabled(getenv("LLAMA_MTP_POSITION_SPLIT"));
}

// Test-only fault injection; unset in production. Values: long, mtp,
// long+rollback, mtp+rollback, mtp-allocation or mtp-upload.
static bool adaptive_test_fault(const char * phase, common_context_profile profile) {
    const char * raw = std::getenv("LLAMA_TEST_ADAPTIVE_TRANSITION_FAIL");
    if (raw == nullptr) {
        return false;
    }

    const std::string value(raw);
    if (std::string(phase) == "rollback-after-residency") {
        return value.find("rollback") != std::string::npos &&
            value.find("rollback-context") == std::string::npos;
    }
    if (std::string(phase) == "rollback-after-context") {
        return value.find("rollback-context") != std::string::npos;
    }

    if (std::string(phase) != "candidate-after-residency") {
        return false;
    }
    if (profile == COMMON_CONTEXT_PROFILE_MTP_SHORT) {
        return value.find("mtp-short") != std::string::npos;
    }
    if (profile == COMMON_CONTEXT_PROFILE_MTP) {
        return value.find("mtp") != std::string::npos &&
            value.find("mtp-short") == std::string::npos;
    }
    if (profile == COMMON_CONTEXT_PROFILE_XLONG) {
        return value.find("xlong") != std::string::npos &&
            value.find("xxlong") == std::string::npos;
    }
    if (profile == COMMON_CONTEXT_PROFILE_XXLONG) {
        return value.find("xxlong") != std::string::npos &&
            value.find("xxxlong") == std::string::npos;
    }
    if (profile == COMMON_CONTEXT_PROFILE_XXXLONG) {
        return value.find("xxxlong") != std::string::npos;
    }
    return value.find("long") != std::string::npos;
}

static llama_mtp_weights_fault adaptive_test_mtp_fault(
        const char * phase, common_context_profile profile, bool mtp_resident) {
    if (!mtp_resident || std::string(phase) != "candidate") {
        return llama_mtp_weights_fault::none;
    }
    const char * raw = std::getenv("LLAMA_TEST_ADAPTIVE_TRANSITION_FAIL");
    if (raw == nullptr) {
        return llama_mtp_weights_fault::none;
    }
    const std::string value(raw);
    if (value.find("mtp-allocation") != std::string::npos) {
        return llama_mtp_weights_fault::allocation;
    }
    if (profile == COMMON_CONTEXT_PROFILE_MTP_SHORT) {
        if (value.find("mtp-upload") != std::string::npos || value.find("mtp-short") != std::string::npos) {
            return llama_mtp_weights_fault::upload;
        }
    } else {
        if (value.find("mtp-upload") != std::string::npos ||
                (value.find("mtp") != std::string::npos && value.find("mtp-short") == std::string::npos)) {
            return llama_mtp_weights_fault::upload;
        }
    }
    return llama_mtp_weights_fault::none;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        llama_token guard_token,
        const common_sampler_accept_callback & on_accept) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        const auto info = common_sampler_accept_with_info(smpl, draft[i], true);
        result.push_back(draft[i]);
        if (on_accept && !on_accept(info)) {
            return result;
        }
    }

    const llama_token sampled = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    const llama_token id = guard_token == LLAMA_TOKEN_NULL ? sampled : guard_token;
    const auto info = common_sampler_accept_with_info(smpl, id, true);
    result.push_back(id);
    if (on_accept) {
        (void) on_accept(info);
    }

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay,
        llama_token guard_token,
        const common_sampler_accept_callback & on_accept) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    auto accept_target = [&](llama_token id) {
        const auto info = common_sampler_accept_with_info(smpl, id, true);
        result.push_back(id);
        return !on_accept || on_accept(info);
    };

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && guard_token == LLAMA_TOKEN_NULL && i + 1 == draft.size();
            if (is_replay_target) {
                if (!accept_target(draft[i])) {
                    return result;
                }
            } else {
                common_sampler_accept(smpl, draft[i], false);
                result.push_back(draft[i]);
            }
            continue;
        }

        (void) accept_target(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    (void) accept_target(guard_token == LLAMA_TOKEN_NULL ? id : guard_token);

    return result;
}

// true if a user message span starts in [lo, hi). Spans are sorted by pos and
// lo/hi are token indices, so they compare directly with span.pos. Used to place
// KVarN checkpoints on the group seam preceding a user message.
static bool server_prompt_spans_has_user_start_in(const common_chat_msg_spans & spans, int32_t lo, int32_t hi) {
    for (const auto & span : spans.spans) {
        const int32_t pos = (int32_t) span.pos;
        if (pos >= hi) {
            break;
        }
        if (span.role == COMMON_CHAT_ROLE_USER && pos >= lo) {
            return true;
        }
    }
    return false;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

static server_gpu_power_slot_state server_gpu_power_slot_state_from_slot_state(slot_state state) {
    switch (state) {
        case SLOT_STATE_IDLE:              return server_gpu_power_slot_state::idle;
        case SLOT_STATE_WAIT_OTHER:        return server_gpu_power_slot_state::wait_other;
        case SLOT_STATE_STARTED:           return server_gpu_power_slot_state::started;
        case SLOT_STATE_PROCESSING_PROMPT: return server_gpu_power_slot_state::processing_prompt;
        case SLOT_STATE_DONE_PROMPT:       return server_gpu_power_slot_state::done_prompt;
        case SLOT_STATE_GENERATING:        return server_gpu_power_slot_state::generating;
    }

    return server_gpu_power_slot_state::idle;
}

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void free() {
        clear();
        tokens.clear();
        tokens.shrink_to_fit();
        n_tokens_alloc = 0;
        n_embd = 0;
    }

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        free();
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

// --- KV restore-reuse: logits sidecar -------------------------------------------
// When a slot's full state is saved to disk (SLOT_SAVE) for a recurrent/hybrid (FULL) model,
// we additionally persist the last decoded token's full-vocab logits in a small sidecar file
// (<state>.logits). On SLOT_RESTORE of an exact-prompt "regenerate" request, those logits let
// the server emit the first token WITHOUT re-decoding into the (un-rewindable) restored
// recurrent state - which would otherwise crash. The sidecar is independent of libllama's
// state-file format (so that format is left untouched) and is purely best-effort: any
// missing/corrupt/vocab-mismatched sidecar degrades gracefully to the existing behavior.
static constexpr uint32_t SLOT_LOGITS_MAGIC   = 0x474C4B4Cu; // "LKLG" (llama kv logits), LE
static constexpr uint32_t SLOT_LOGITS_VERSION = 1u;

static std::string slot_logits_sidecar_path(const std::string & state_filepath) {
    return state_filepath + ".logits";
}

// Best-effort "touch": bump the mtime of a unified snapshot and optional .logits sidecar to now,
// so a snapshot that is REUSED (read/restored) but never rewritten is treated as
// recently-used by the mtime LRU. Without this, the LRU is least-recently-WRITTEN, which would
// evict a hot base snapshot that N forked requests keep restoring from (it never gets rewritten).
// Never throws and never errors out the caller: every failure is swallowed via error_code (the
// file may have been concurrently evicted by another process; that is harmless here). This only
// runs on a successful restore, off the generation hot path.
static void auto_touch_unit(const std::string & state_filepath) {
    const auto now = std::filesystem::file_time_type::clock::now();
    std::error_code ec;
    std::filesystem::last_write_time(state_filepath, now, ec);
    std::filesystem::last_write_time(slot_logits_sidecar_path(state_filepath), now, ec);
}

// Best-effort write of the logits sidecar. Returns the number of bytes written (0 on failure or
// when there is nothing valid to write). Never throws. The file is written to a temp path and
// atomically renamed so a partial/interrupted write can never leave a corrupt sidecar in place.
// Fields are serialized byte-by-byte little-endian (not a raw struct fwrite) for portability;
// the float payload is documented LE-only, matching llama.cpp's native-LE state-file contract.
static size_t slot_logits_write(const std::string & state_filepath,
                                const std::vector<float> & logits,
                                int32_t n_vocab,
                                uint32_t n_tokens) {
    if (logits.empty() || (int32_t) logits.size() != n_vocab || n_vocab <= 0) {
        return 0;
    }
    const std::string sidecar = slot_logits_sidecar_path(state_filepath);
    static std::atomic<uint64_t> s_logits_nonce{0};
    const std::string tmp = sidecar + ".tmp-" + std::to_string((long) getpid()) + "-" +
        std::to_string(s_logits_nonce.fetch_add(1, std::memory_order_relaxed));

    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) {
        return 0;
    }
    auto put_u32 = [&](uint32_t v) {
        const unsigned char b[4] = {
            (unsigned char)( v        & 0xFF),
            (unsigned char)((v >> 8)  & 0xFF),
            (unsigned char)((v >> 16) & 0xFF),
            (unsigned char)((v >> 24) & 0xFF),
        };
        f.write((const char *) b, 4);
    };
    put_u32(SLOT_LOGITS_MAGIC);
    put_u32(SLOT_LOGITS_VERSION);
    put_u32((uint32_t) n_vocab);
    put_u32(n_tokens);
    f.write((const char *) logits.data(), (std::streamsize) logits.size() * sizeof(float));
    f.flush();
    if (!f.good()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return 0;
    }
    f.close();
    std::error_code ec;
    std::filesystem::rename(tmp, sidecar, ec); // atomic replace
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return 0;
    }
    return 16 + logits.size() * sizeof(float);
}

static bool slot_logits_read(const std::string & state_filepath, int32_t expect_n_vocab,
                             uint32_t expect_n_tokens, std::vector<float> & out);

// Validate a logits sidecar before it is moved aside for replacement. The
// stored token count may be an aligned checkpoint smaller than the full state
// header, so it is bounded by the state token count rather than required to be
// equal. The payload, vocabulary and exact file size are still checked.
static bool slot_logits_validate(const std::string & state_filepath, int32_t n_vocab,
                                 uint32_t max_tokens, uint32_t * token_count = nullptr) {
    if (token_count) *token_count = 0;
    const std::string sidecar = slot_logits_sidecar_path(state_filepath);
    std::ifstream input(sidecar, std::ios::binary | std::ios::ate);
    if (!input || n_vocab <= 0) {
        return false;
    }
    const auto end = input.tellg();
    if (end != std::streamoff(16) + std::streamoff(n_vocab) * std::streamoff(sizeof(float))) {
        return false;
    }
    input.seekg(0);
    auto get_u32 = [&](uint32_t & value) {
        unsigned char b[4];
        if (!input.read(reinterpret_cast<char *>(b), 4)) return false;
        value = uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
        return true;
    };
    uint32_t magic = 0, version = 0, vocab = 0, tokens = 0;
    if (!get_u32(magic) || !get_u32(version) || !get_u32(vocab) || !get_u32(tokens) ||
            magic != SLOT_LOGITS_MAGIC || version != SLOT_LOGITS_VERSION ||
            vocab != uint32_t(n_vocab) || tokens == 0 || tokens > max_tokens) {
        return false;
    }
    std::vector<float> ignored;
    if (!slot_logits_read(state_filepath, n_vocab, tokens, ignored)) {
        return false;
    }
    if (token_count) *token_count = tokens;
    return true;
}

// Read a logits sidecar. Returns true and fills `out` (size n_vocab) iff a valid sidecar exists
// whose vocab matches `expect_n_vocab` AND whose recorded token count matches `expect_n_tokens`
// (the count of the state just restored). The token-count check is AUTHORITATIVE: it binds the
// sidecar to the exact state it was saved against, so a sidecar that was somehow written for a
// different state length can never be reused. Any mismatch / short read / missing file => false
// with `out` cleared, so the caller falls back to existing behavior. Never throws.
static bool slot_logits_read(const std::string & state_filepath,
                             int32_t expect_n_vocab,
                             uint32_t expect_n_tokens,
                             std::vector<float> & out) {
    out.clear();
    if (expect_n_vocab <= 0) {
        return false;
    }
    const std::string sidecar = slot_logits_sidecar_path(state_filepath);
    std::ifstream f(sidecar, std::ios::binary);
    if (!f) {
        return false;
    }
    auto get_u32 = [&](uint32_t & v) -> bool {
        unsigned char b[4];
        f.read((char *) b, 4);
        if (f.gcount() != 4) {
            return false;
        }
        v = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
        return true;
    };
    uint32_t magic = 0, version = 0, n_vocab = 0, n_tokens = 0;
    if (!get_u32(magic) || !get_u32(version) || !get_u32(n_vocab) || !get_u32(n_tokens)) {
        return false;
    }
    if (magic != SLOT_LOGITS_MAGIC || version != SLOT_LOGITS_VERSION ||
        (int32_t) n_vocab != expect_n_vocab || n_tokens != expect_n_tokens) {
        return false;
    }
    out.resize(n_vocab);
    const std::streamsize want = (std::streamsize) n_vocab * (std::streamsize) sizeof(float);
    f.read((char *) out.data(), want);
    if (f.gcount() != want) {
        out.clear();
        return false;
    }
    bool has_finite = false;
    for (float logit : out) {
        if (std::isnan(logit) || logit == INFINITY) {
            out.clear();
            return false;
        }
        has_finite = has_finite || std::isfinite(logit);
    }
    if (!has_finite) {
        out.clear();
        return false;
    }
    return true;
}

// --- KV restore-reuse: bounded unified snapshot store ----------------------------
// One snapshot = a canonical state file plus its optional <name>.logits sidecar.
// Legacy .meta sidecars are still accounted with their old state during migration,
// but new route and auto snapshots use the same native/footer file.
struct slot_save_unit {
    std::string state_path;
    std::string sidecar_path; // "<state>.logits", "" if none
    std::string meta_path;    // legacy "<state>.meta", "" if none
    std::string ckpt_path;
    std::string ckpts_path;
    uintmax_t   bytes = 0;
    std::filesystem::file_time_type mtime;
};

// Evict only a marked non-native envelope or a fully verified legacy LLAMASLT
// without a native trailer. Unknown, corrupt and native host/Xbox pairs remain
// pinned; deleting one half cannot release or recover the other half safely.
// Callers hold the store publication lock while making the eviction decision.
static bool slot_save_known_non_native(const std::string & path, server_route_state_store_lock * store_lock) {
    return server_route_state_replace_allowed(path, store_lock);
}

// A pre-publication budget reservation for the unified store. It holds
// exclusive eviction locks on the exact victims while the state writer holds
// the store lock, so another publisher cannot change the decision and a
// failed publication never evicts an older valid snapshot.
struct unified_snapshot_limit_plan {
    std::string dir;
    std::string just_written;
    int32_t max_count = 0;
    int64_t max_bytes = 0;
    server_route_state_store_lock * store_lock = nullptr;
    std::vector<slot_save_unit> victims;
    std::vector<std::unique_ptr<server_route_state_lease>> locks;
    bool quota_blocked = false;

    bool prepare(uint64_t incoming_bytes) {
        victims.clear();
        locks.clear();
        quota_blocked = false;
        if (!store_lock || !store_lock->owns_exclusive_for(
                    (std::filesystem::path(dir) / ".retention-authority").string())) {
            return false;
        }
        std::error_code staging_ec;
        if (server_snapshot_retention::has_unresolved_staging(dir, staging_ec) || staging_ec) {
            SRV_WRN("unified snapshot budget refused: unresolved staging in %s\n", dir.c_str());
            return false;
        }
        if (max_count <= 0 && max_bytes <= 0) {
            return true;
        }
        const auto reject = [this](const char * reason) {
            SRV_WRN("unified snapshot budget preflight rejected: %s dir=%s\n", reason, dir.c_str());
            return false;
        };
        std::error_code ec;
        std::vector<slot_save_unit> units;
        std::set<std::string> present;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code fec;
            if (it->is_regular_file(fec) && !fec) {
                present.insert(it->path().string());
            } else if (fec) {
                return reject("directory entry inspection failed");
            }
        }
        if (ec) {
            return reject("directory enumeration failed");
        }
        ec.clear();
        for (const auto & path : present) {
            if (path.empty()) {
                continue;
            }
            if ((path.size() >= 4 && path.compare(path.size() - 4, 4, ".tmp") == 0) ||
                    path.find(".tmp-") != std::string::npos ||
                    (path.size() >= 6 && path.compare(path.size() - 6, 6, ".lease") == 0) ||
                    (path.size() >= 5 && path.compare(path.size() - 5, 5, ".lock") == 0) ||
                    (path.size() >= 4 && path.compare(path.size() - 4, 4, ".ref") == 0) ||
                    server_native_refs::is_journal_file(std::filesystem::path(path).filename().string())) {
                continue;
            }
            if (path.size() >= 7 && path.compare(path.size() - 7, 7, ".logits") == 0 &&
                    present.count(path.substr(0, path.size() - 7))) {
                continue;
            }
            if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".meta") == 0 &&
                    present.count(path.substr(0, path.size() - 5))) {
                continue;
            }
            if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".ckpt") == 0 &&
                    present.count(path.substr(0, path.size() - 5))) {
                continue;
            }
            if (path.size() >= 6 && path.compare(path.size() - 6, 6, ".ckpts") == 0 &&
                    present.count(path.substr(0, path.size() - 6))) {
                continue;
            }
            slot_save_unit unit;
            unit.state_path = path;
            unit.bytes = std::filesystem::file_size(path, ec);
            if (ec) {
                return reject("snapshot size inspection failed");
            }
            const std::string logits = path + ".logits";
            if (present.count(logits)) {
                const auto bytes = std::filesystem::file_size(logits, ec);
                if (ec || bytes > UINTMAX_MAX - unit.bytes) {
                    return reject("snapshot logits size inspection failed");
                }
                unit.sidecar_path = logits;
                unit.bytes += bytes;
                ec.clear();
            }
            const std::string meta = path + ".meta";
            if (present.count(meta)) {
                const auto bytes = std::filesystem::file_size(meta, ec);
                if (ec || bytes > UINTMAX_MAX - unit.bytes) {
                    return reject("snapshot metadata size inspection failed");
                }
                unit.meta_path = meta;
                unit.bytes += bytes;
                ec.clear();
            }
            for (const auto & suffix : {std::string(".ckpt"), std::string(".ckpts")}) {
                const std::string sidecar = path + suffix;
                if (present.count(sidecar)) {
                    const auto bytes = std::filesystem::file_size(sidecar, ec);
                    if (ec || bytes > UINTMAX_MAX - unit.bytes) {
                        return reject("snapshot checkpoint size inspection failed");
                    }
                    (suffix == ".ckpt" ? unit.ckpt_path : unit.ckpts_path) = sidecar;
                    unit.bytes += bytes;
                }
            }
            unit.mtime = std::filesystem::last_write_time(path, ec);
            if (ec) {
                return reject("snapshot timestamp inspection failed");
            }
            units.push_back(std::move(unit));
        }

        size_t count = units.size();
        uintmax_t total = 0;
        bool replacing = false;
        uintmax_t replaced_bytes = 0;
        for (const auto & unit : units) {
            if (unit.bytes > UINTMAX_MAX - total) {
                return reject("snapshot byte total overflow");
            }
            total += unit.bytes;
            if (unit.state_path == just_written) {
                replacing = true;
                replaced_bytes = unit.bytes;
            }
        }
        if (replacing) {
            count = count > 0 ? count - 1 : 0;
            total -= std::min(total, replaced_bytes);
        }
        ++count; // the incoming published snapshot
        if (incoming_bytes > UINT64_MAX - total) {
            return reject("incoming snapshot byte total overflow");
        }
        total += incoming_bytes;
        if (max_bytes > 0 && incoming_bytes > (uint64_t) max_bytes) {
            return reject("incoming snapshot exceeds byte cap");
        }

        std::sort(units.begin(), units.end(), [](const slot_save_unit & a, const slot_save_unit & b) {
            return a.mtime < b.mtime;
        });
        for (const auto & unit : units) {
            if ((max_count <= 0 || count <= (size_t) max_count) &&
                    (max_bytes <= 0 || total <= (uintmax_t) max_bytes)) {
                break;
            }
            if (unit.state_path == just_written) {
                continue; // replacement is accounted above, never delete the old inode
            }
            // Sidecars are preserved until their ownership is validated. A
            // filename suffix alone is not proof that it belongs to the state.
            if (!unit.sidecar_path.empty() || !unit.meta_path.empty() ||
                    !unit.ckpt_path.empty() || !unit.ckpts_path.empty()) {
                continue;
            }
            if (!slot_save_known_non_native(unit.state_path, store_lock)) {
                continue; // published pair, old unmarked file, or unreadable metadata
            }
            auto lock = std::make_unique<server_route_state_lease>(unit.state_path,
                    server_route_state_lock_mode::eviction);
            if (!lock->acquired()) {
                continue; // live reader/publication: safe protected candidate
            }
            locks.push_back(std::move(lock));
            victims.push_back(unit);
            count = count > 0 ? count - 1 : 0;
            total -= std::min(total, (uintmax_t) unit.bytes);
        }
        const bool fits = (max_count <= 0 || count <= (size_t) max_count) &&
            (max_bytes <= 0 || total <= (uintmax_t) max_bytes);
        if (!fits) {
            victims.clear();
            locks.clear();
            quota_blocked = true;
            return reject("all remaining candidates are protected or limits cannot fit");
        }
        return true;
    }

    bool commit() noexcept {
        if (victims.empty()) return true;
        try {
            server_snapshot_retention::filesystem_ops ops;
            std::vector<std::string> names;
            for (const auto & unit : victims) names.push_back(std::filesystem::path(unit.state_path).filename().string());
            const auto staged = server_snapshot_retention::run(std::filesystem::path(dir), *store_lock, names,
                [this](const std::filesystem::path & path) {
                    for (size_t i = 0; i < victims.size(); ++i) {
                        if (std::filesystem::path(victims[i].state_path).lexically_normal() == path.lexically_normal())
                            return i < locks.size() && locks[i] && locks[i]->acquired();
                    }
                    return false;
                },
                [this](const std::filesystem::path & path) {
                    for (const auto & unit : victims) {
                        if (std::filesystem::path(unit.state_path).lexically_normal() == path.lexically_normal() &&
                                slot_save_known_non_native(unit.state_path, store_lock))
                            return server_snapshot_retention::classification::local_only;
                    }
                    return server_snapshot_retention::classification::unknown;
                }, []() { return true; }, ops);
            const bool ok = staged.state == server_snapshot_retention::outcome::committed ||
                            staged.state == server_snapshot_retention::outcome::cleanup_incomplete;
            if (staged.state != server_snapshot_retention::outcome::committed) {
                SRV_WRN("unified snapshot retention: %s\n", staged.reason.c_str());
            }
            victims.clear();
            locks.clear();
            return ok;
        } catch (const std::exception & error) {
            SRV_WRN("unified snapshot retention failed before commit: %s\n", error.what());
            victims.clear();
            locks.clear();
            return false;
        } catch (...) {
            SRV_WRN("%s", "unified snapshot retention failed before commit\n");
            victims.clear();
            locks.clear();
            return false;
        }
    }
};

// Apply the same protected, reversible quota plan to legacy slot writes. The
// caller removes a newly created just_written file if admission is rejected.
static void slot_save_enforce_limits(const std::string & dir,
                                     int32_t max_count, int64_t max_bytes,
                                     const std::string & just_written,
                                     bool & oversized,
                                     server_route_state_store_lock * store_lock = nullptr) {
    oversized = false;
    std::unique_ptr<server_route_state_store_lock> owned_store;
    if (!store_lock) {
        owned_store = std::make_unique<server_route_state_store_lock>(dir,
                server_route_state_store_lock_mode::exclusive_try);
        store_lock = owned_store.get();
    }
    if (!store_lock->owns_exclusive_for(just_written)) {
        oversized = true;
        return;
    }
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(just_written, ec);
    if (ec || std::filesystem::is_symlink(status) || !std::filesystem::is_regular_file(status)) {
        oversized = true;
        return;
    }
    uint64_t bytes = 0;
    for (const auto & suffix : {std::string(), std::string(".logits"), std::string(".meta"),
                                std::string(".ckpt"), std::string(".ckpts")}) {
        const auto component = just_written + suffix;
        const auto component_status = std::filesystem::symlink_status(component, ec);
        if (ec == std::errc::no_such_file_or_directory ||
                (!ec && component_status.type() == std::filesystem::file_type::not_found)) {
            ec.clear();
            if (suffix.empty()) { oversized = true; return; }
            continue;
        }
        if (ec || std::filesystem::is_symlink(component_status) ||
                !std::filesystem::is_regular_file(component_status)) {
            oversized = true;
            return;
        }
        const auto size = std::filesystem::file_size(component, ec);
        if (ec || size > UINT64_MAX - bytes) { oversized = true; return; }
        bytes += size;
    }
    unified_snapshot_limit_plan plan;
    plan.dir = dir;
    plan.just_written = just_written;
    plan.store_lock = store_lock;
    plan.max_count = max_count;
    plan.max_bytes = max_bytes;
    oversized = !plan.prepare(bytes) || !plan.commit();
}

// ---------------------------------------------------------------------------
// --- Auto disk prompt/KV cache (opt-in: --slot-save-auto) ---
//
// Persists per-slot KV snapshots to disk as the canonical native/footer
// envelope (tokens, identity, layout and optional embedded logits) and indexes
// them by a chained hash over token IDs, so a cold process can reuse a warm
// process's KV with no client/router involvement. Legacy .meta/.logits pairs
// are read only for validated one-time adoption; new saves do not create them.
//
// Design invariants (all must hold; comments below reference them by number):
//   1. Off by default: every hook's FIRST statement is auto_cache_enabled(); when
//      false there is no scan, index, hashing, or allocation - behavior is unchanged.
//   2. Never restore on hash alone: the snapshot's token-ID array must byte-compare
//      equal to the request prefix before any restore (collision-safe).
//   3. Model identity: each snapshot carries a fingerprint (model/vocab/ctx/rope/
//      KV-type/FULL-vs-attention/LoRA); a mismatch refuses the restore.
//   4. Fallback totality: any failure (corrupt file, fp/vocab mismatch, IO error,
//      no match) falls back to a normal prefill - never crash, never wrong output.
//   5. Hot-path purity: the multi-GB save runs only at a prompt branch boundary
//      (before the final prompt token) or slot release/reassign, never between
//      sampled generation tokens; restore happens once before prefill.
//
// Concurrency: all slot work runs on the single server-loop thread, so the index is
// single-threaded and the mutex below is uncontended today; it becomes load-bearing
// only if the save I/O is later moved to a worker thread (do not make save async
// without keeping the mutex honest). Independent of legacy --prompt-cache and the
// in-memory prefix-reuse path; auto-restore fires only when in-memory reuse is poor.
// ---------------------------------------------------------------------------

static constexpr uint32_t SLOT_META_MAGIC   = 0x544D4B4Cu; // "LKMT" (llama kv meta), LE
static constexpr uint32_t SLOT_META_VERSION = 1u;

// Model/quant/context fingerprint that MUST match for a restore to be sound. All
// fields are stable inference-affecting identity captured once at model load and
// compared by exact equality (pure-CPU int compares). See invariant 3. The blob
// produced by llama_state_seq_save_file is only safe to load into a context with
// identical KV geometry - a Q4_0-KV blob loaded into an F16 ctx, or a different
// rope/yarn scale (positions are baked into the saved state), silently corrupts -
// so cache_type_k/v and rope_scale are NOT optional.
struct model_fp {
    uint64_t fp_model      = 0; // hash of llama_model_desc + size + n_params (+ n_embd/n_layer)
    uint32_t fp_n_vocab    = 0;
    uint32_t fp_n_ctx_train= 0;
    uint32_t fp_n_embd     = 0;
    uint32_t fp_n_layer    = 0;
    uint32_t fp_rope_type  = 0;
    uint32_t fp_cache_k    = 0; // ggml_type of K cache (enum int)
    uint32_t fp_cache_v    = 0; // ggml_type of V cache (enum int)
    uint32_t fp_n_ctx      = 0; // effective per-seq n_ctx
    uint32_t fp_kv_full    = 0; // 1 if COMMON_CONTEXT_SEQ_RM_TYPE_FULL else 0
    uint32_t fp_block      = 0; // slot_save_block this snapshot was hashed with
    uint64_t fp_rope_scale = 0; // bit-pattern of effective rope_freq_scale (position-critical)
    // rope_freq_base and ALL YaRN params also bake positions into the saved KV state exactly as
    // rope_freq_scale does - a same-model run differing only in --rope-freq-base or any --yarn-*
    // flag would otherwise pass the fingerprint and silently restore positionally-corrupt state.
    // All are bit-cast (float->u32) into identity; yarn_orig_ctx is an int. "0/negative = use
    // model-trained value" is normalized in auto_compute_fingerprint so equal effective configs match.
    uint64_t fp_rope_base       = 0; // bit-pattern of effective rope_freq_base
    uint32_t fp_yarn_ext        = 0; // bit-pattern of yarn_ext_factor
    uint32_t fp_yarn_attn       = 0; // bit-pattern of yarn_attn_factor
    uint32_t fp_yarn_beta_fast  = 0; // bit-pattern of yarn_beta_fast
    uint32_t fp_yarn_beta_slow  = 0; // bit-pattern of yarn_beta_slow
    uint32_t fp_yarn_orig_ctx   = 0; // yarn_orig_ctx (int)
    uint64_t fp_lora       = 0; // hash of active LoRA-set ids+scales (0 if none)
    // refuse cross-shape restores: 1 if the server was launched with --mmproj (mctx != nullptr),
    // else 0. The auto-cache only ever persists text-only prefixes, but mmproj-aware rope (M-RoPE)
    // and projector wiring CAN alter the text KV layout, so we conservatively REFUSE to cross-load
    // a text-only-server snapshot into an mmproj server (or vice-versa) - they get disjoint stores.
    // Removing this bit later would require proving the text KV layout is identical across the two
    // deployment shapes.
    uint32_t fp_mmproj_loaded   = 0;

    // exact field-by-field equality (C++17: no defaulted operator==). Any difference REFUSES the
    // restore (invariant 3). Note: fp_block is intentionally part of identity - a snapshot hashed
    // with a different block size cannot be longest-prefix-matched against the current index.
    bool operator==(const model_fp & o) const {
        return fp_model == o.fp_model && fp_n_vocab == o.fp_n_vocab &&
               fp_n_ctx_train == o.fp_n_ctx_train && fp_n_embd == o.fp_n_embd &&
               fp_n_layer == o.fp_n_layer && fp_rope_type == o.fp_rope_type &&
               fp_cache_k == o.fp_cache_k && fp_cache_v == o.fp_cache_v &&
               fp_n_ctx == o.fp_n_ctx && fp_kv_full == o.fp_kv_full &&
               fp_block == o.fp_block && fp_rope_scale == o.fp_rope_scale &&
               fp_rope_base == o.fp_rope_base && fp_yarn_ext == o.fp_yarn_ext &&
               fp_yarn_attn == o.fp_yarn_attn && fp_yarn_beta_fast == o.fp_yarn_beta_fast &&
               fp_yarn_beta_slow == o.fp_yarn_beta_slow && fp_yarn_orig_ctx == o.fp_yarn_orig_ctx &&
               fp_lora == o.fp_lora && fp_mmproj_loaded == o.fp_mmproj_loaded;
    }
};

// 64-bit chained block hash over token IDs. Each token folds via FNV-1a then a
// splitmix avalanche; block k's output seeds block k+1, so the hash at every block
// boundary commits to the ENTIRE prefix [0, (k+1)*B). Collision resistance is only
// a candidate-narrowing accelerator: we NEVER trust it alone (invariant 2) - the
// caller byte-verifies tokens before any restore. Block boundaries are the only
// resumable prefix lengths (vLLM-APC / SGLang-radix granularity).
static inline uint64_t auto_hash_mix(uint64_t h, int32_t tok) {
    h ^= (uint64_t) (uint32_t) tok;
    h *= 0x100000001b3ULL;                                  // FNV-1a 64-bit prime
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 32; // splitmix64 finalize
    return h;
}

// Returns, for each block boundary b in [1 .. n/B], the cumulative chain hash
// committing to tokens[0 .. b*B). out[k] = hash of prefix length (k+1)*B. The
// chain is salted with `salt` (the model fingerprint hash) so two different models
// can never produce the same boundary hash for identical tokens. A trailing
// partial block is NOT a boundary (only whole-block prefixes are index keys).
static std::vector<uint64_t> auto_block_hashes(const llama_tokens & toks, int B, uint64_t salt) {
    std::vector<uint64_t> out;
    if (B <= 0) {
        return out;
    }
    out.reserve(toks.size() / (size_t) B);
    uint64_t h = 0xcbf29ce484222325ULL ^ salt; // FNV offset basis, fingerprint-salted
    for (size_t i = 0; i < toks.size(); ++i) {
        h = auto_hash_mix(h, toks[i]);
        if ((i + 1) % (size_t) B == 0) {
            out.push_back(h);
        }
    }
    return out;
}

static constexpr uint32_t AUTO_INDEX_DEFAULT_BLOCK = 256;

static inline uint32_t auto_index_block(uint32_t block) {
    return block > 0 ? block : AUTO_INDEX_DEFAULT_BLOCK;
}

static inline uint64_t auto_boundary_key(uint32_t block, uint64_t boundary) {
    return auto_hash_mix(boundary, (int32_t) auto_index_block(block));
}

// A snapshot can share a block boundary with other branches.
struct auto_cache_entry {
    std::string state_path; // full canonical unified snapshot path
    uint32_t    n_tokens = 0;
    uint32_t    index_block = AUTO_INDEX_DEFAULT_BLOCK;
    std::string model;
    std::string layout;
    bool native_candidate = false; // classification at the selected lookup
};

// Keep all candidates for each boundary; select by verified token prefix.
struct auto_cache_index {
    std::mutex mtx;
    std::unordered_multimap<uint64_t, auto_cache_entry> by_boundary;
    std::unordered_set<std::string> indexed_files;    // state paths already scanned (incremental refresh)
    std::set<uint32_t> index_blocks;                  // blocks found in the shared store
    std::filesystem::file_time_type dir_mtime{};      // dir mtime as of the last scan
    std::chrono::steady_clock::time_point last_refresh{}; // throttle: skip stat storms in a burst
};

// Cross-process refresh throttle: at most one dir-mtime stat per this interval on the hot lookup
// path (a forced refresh on a lookup miss bypasses it). Sub-second so a peer's new snapshot is
// visible within ~1 prefill of being written - effectively immediate from the user's view.
static constexpr int AUTO_REFRESH_MIN_MS = 1000;

// Sidecar path twins for an auto snapshot's state file. `.logits` is the committed
// (byte-identical) regenerate sidecar; `.meta` is the NEW tokens+fingerprint
// sidecar this feature adds so the startup scan / pre-restore verify reads only a
// tiny file, never the multi-GB state.
static std::string slot_meta_sidecar_path(const std::string & state_filepath) {
    return state_filepath + ".meta";
}

// Best-effort atomic write of the .meta sidecar (LE, temp+rename - the exact idiom
// of slot_logits_write). Layout: magic/version, fingerprint fields, tok_count,
// chain_hash, then int32 tokens[tok_count]. Returns true on success. Never throws.
static bool slot_meta_write(const std::string & state_filepath,
                            const model_fp & fp,
                            const llama_tokens & toks,
                            uint64_t chain_hash) {
    const std::string sidecar = slot_meta_sidecar_path(state_filepath);
    const std::string tmp     = sidecar + ".tmp";

    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) {
        return false;
    }
    auto put_u32 = [&](uint32_t v) {
        const unsigned char b[4] = {
            (unsigned char)( v        & 0xFF),
            (unsigned char)((v >> 8)  & 0xFF),
            (unsigned char)((v >> 16) & 0xFF),
            (unsigned char)((v >> 24) & 0xFF),
        };
        f.write((const char *) b, 4);
    };
    auto put_u64 = [&](uint64_t v) {
        put_u32((uint32_t)(v & 0xFFFFFFFFu));
        put_u32((uint32_t)(v >> 32));
    };
    put_u32(SLOT_META_MAGIC);
    put_u32(SLOT_META_VERSION);
    put_u64(fp.fp_model);
    put_u32(fp.fp_n_vocab);
    put_u32(fp.fp_n_ctx_train);
    put_u32(fp.fp_n_embd);
    put_u32(fp.fp_n_layer);
    put_u32(fp.fp_rope_type);
    put_u32(fp.fp_cache_k);
    put_u32(fp.fp_cache_v);
    put_u32(fp.fp_n_ctx);
    put_u32(fp.fp_kv_full);
    put_u32(fp.fp_block);
    put_u64(fp.fp_rope_scale);
    // rope_freq_base + YaRN fingerprint fields
    put_u64(fp.fp_rope_base);
    put_u32(fp.fp_yarn_ext);
    put_u32(fp.fp_yarn_attn);
    put_u32(fp.fp_yarn_beta_fast);
    put_u32(fp.fp_yarn_beta_slow);
    put_u32(fp.fp_yarn_orig_ctx);
    put_u64(fp.fp_lora);
    // mmproj deployment-shape bit - refuses cross-shape restores.
    put_u32(fp.fp_mmproj_loaded);
    put_u32((uint32_t) toks.size());
    put_u64(chain_hash);
    // token IDs as raw LE int32 (llama_token == int32_t; llama.cpp's on-disk
    // contract is native-LE, matching slot_logits_write's float payload).
    f.write((const char *) toks.data(), (std::streamsize) toks.size() * sizeof(int32_t));
    f.flush();
    if (!f.good()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    f.close();
    std::error_code ec;
    std::filesystem::rename(tmp, sidecar, ec); // atomic replace
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

// Read a .meta sidecar. Returns true and fills `fp_out` + `toks_out` iff a valid
// sidecar exists. Any short read / bad magic / version mismatch => false with
// outputs cleared (invariant 4). Never throws. Note: `chain_hash` is recorded for
// debuggability but the authority for reuse is always the byte-compared tokens.
static bool slot_meta_read(const std::string & state_filepath,
                           model_fp & fp_out,
                           llama_tokens & toks_out, uint32_t max_tokens) {
    fp_out = model_fp{};
    toks_out.clear();
    const std::string sidecar = slot_meta_sidecar_path(state_filepath);
    std::ifstream f(sidecar, std::ios::binary);
    if (!f) {
        return false;
    }
    auto get_u32 = [&](uint32_t & v) -> bool {
        unsigned char b[4];
        f.read((char *) b, 4);
        if (f.gcount() != 4) {
            return false;
        }
        v = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
        return true;
    };
    auto get_u64 = [&](uint64_t & v) -> bool {
        uint32_t lo = 0, hi = 0;
        if (!get_u32(lo) || !get_u32(hi)) {
            return false;
        }
        v = (uint64_t) lo | ((uint64_t) hi << 32);
        return true;
    };
    uint32_t magic = 0, version = 0;
    if (!get_u32(magic) || !get_u32(version)) {
        return false;
    }
    if (magic != SLOT_META_MAGIC || version != SLOT_META_VERSION) {
        return false;
    }
    model_fp fp;
    uint32_t tok_count = 0;
    uint64_t chain_hash = 0;
    if (!get_u64(fp.fp_model)         || !get_u32(fp.fp_n_vocab)       || !get_u32(fp.fp_n_ctx_train) ||
        !get_u32(fp.fp_n_embd)        || !get_u32(fp.fp_n_layer)       || !get_u32(fp.fp_rope_type)   ||
        !get_u32(fp.fp_cache_k)       || !get_u32(fp.fp_cache_v)       || !get_u32(fp.fp_n_ctx)       ||
        !get_u32(fp.fp_kv_full)       || !get_u32(fp.fp_block)         || !get_u64(fp.fp_rope_scale)  ||
        // rope_freq_base + YaRN - must be read in the same order slot_meta_write emits.
        !get_u64(fp.fp_rope_base)     || !get_u32(fp.fp_yarn_ext)      || !get_u32(fp.fp_yarn_attn)   ||
        !get_u32(fp.fp_yarn_beta_fast)|| !get_u32(fp.fp_yarn_beta_slow)|| !get_u32(fp.fp_yarn_orig_ctx)||
        // mmproj deployment-shape bit - read in the same order slot_meta_write emits.
        !get_u64(fp.fp_lora)          || !get_u32(fp.fp_mmproj_loaded) ||
        !get_u32(tok_count)           || !get_u64(chain_hash)) {
        return false;
    }
    (void) chain_hash;
    const auto payload_start = f.tellg();
    f.seekg(0, std::ios::end);
    const auto payload_end = f.tellg();
    const std::streamsize want = (std::streamsize) tok_count * sizeof(int32_t);
    if (!f || tok_count > max_tokens || tok_count > fp.fp_n_ctx || tok_count > INT32_MAX || payload_end - payload_start != want) {
        return false;
    }
    f.seekg(payload_start);
    toks_out.resize(tok_count);
    f.read((char *) toks_out.data(), want);
    if (f.gcount() != want) {
        toks_out.clear();
        return false;
    }
    fp_out = fp;
    return true;
}

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;
    bool draft_owns_state = false;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;
    std::vector<common_speculative_token_dist> spec_dists;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    llama_token spec_guard_token = LLAMA_TOKEN_NULL;
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // Effective position-split boundary P of the bound target context (0 =
    // split disabled). Captured at bind time because the adaptive profile can
    // switch between split and non-split tiers; used by the phase-1 MTP
    // fallback to never draft across P (LLAMA_MTP_POSITION_SPLIT=1).
    uint32_t position_split_p = 0;

    int32_t n_prompt_tokens_cache     = 0;
    int32_t n_prompt_tokens_processed = 0;
    int32_t n_prompt_tokens_lcp       = 0;
    int32_t n_prompt_tokens_planned   = 0;
    bool prompt_cache_metrics_pending = false;
    std::string prompt_cache_source   = "none";
    std::string prompt_cache_reason   = "none";

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;
    int32_t n_ctx_reservation = 0;
    int32_t n_kv_reservation = 0;
    bool clear_context_on_release = false;
    // Target-only adaptive snapshots need one real target suffix decode before MTP can resume.
    bool bootstrap_pending = false;
    // A rejected MTP bootstrap retries this request from an empty context and
    // must not immediately restore the same target-only snapshot again.
    bool bootstrap_cold_fallback = false;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;
    bool just_restored  = false; // set on disk slot-restore; one-shot, gates restored-slot KV reuse

    // --- KV restore-reuse (logits sidecar) ---
    // Full-vocab logits of this slot's most recently sampled token, captured at sample time
    // (only populated for FULL/recurrent models when --slot-save-path is set). Serialized to the
    // <state>.logits sidecar on SLOT_SAVE so a later exact-prompt "regenerate" can emit the first
    // token WITHOUT re-decoding into the (un-rewindable) restored recurrent state.
    std::vector<float> logits_last;     // size n_vocab when valid, else empty
    // Token count of the prompt-state that `logits_last` corresponds to (i.e. the slot's KV/token
    // length at the moment of capture). Used to BIND the captured distribution to a specific state:
    // a sidecar is only written when this equals the saved snapshot's token_count, so a stale
    // distribution (e.g. left over from a prior task, or skipped on a spec-decode step) can never
    // be serialized against a mismatched state. -1 = no valid capture.
    int32_t logits_last_n_tokens = -1;
    // Logits loaded from a sidecar at SLOT_RESTORE, consumed once by the restore-continue path.
    std::vector<float> restored_logits; // size n_vocab when a valid sidecar was loaded, else empty

    stop_type stop;
    std::string stop_detail;

    server_loop_guard loop_guard;
    int32_t loop_guard_interventions = 0;
    server_loop_guard_telemetry loop_guard_event;
    int32_t reasoning_output_tokens = 0;
    int32_t visible_output_tokens = 0;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    void prompt_reset_after_memory_clear() {
        dflash_deferred_rows = 0;
        prompt.clear();
        n_prompt_tokens_cache = 0;
        n_prompt_tokens_lcp = 0;
        n_prompt_tokens_planned = 0;
        prompt_cache_metrics_pending = false;
        prompt_cache_source = "none";
        prompt_cache_reason = "memory_cleared";
        spec_ckpt.clear();
    }

    server_prompt_cache_state * prompt_save(server_prompt_cache & prompt_cache) const {
        if ((task && !task->params.cache_prompt) || (!task && task_prev && !task_prev->params.cache_prompt)) {
            prompt_cache.last_reason = "outgoing task disabled prompt caching";
            return nullptr;
        }
        const int64_t t_start = ggml_time_us();
        llama_context * ctx_dft_state = draft_owns_state ? ctx_dft : nullptr;
        const bool saved = prompt_cache.save(prompt, ctx_tgt, ctx_dft_state, spec, id);
        if (!saved) {
            SLT_TRC(*this, "prompt cache save miss: %s\n", prompt_cache.last_reason.c_str());
            return nullptr;
        }
        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        return &prompt_cache.states.back();
    }

    server_prompt_cache_result prompt_load_result(server_prompt_cache & prompt_cache, const server_tokens & tokens,
            const server_prompt_cache_state * excluded = nullptr,
            int32_t reuse_alignment = 1, uint32_t native_rollback_limit = UINT32_MAX,
            const std::vector<common_adapter_lora_info> * lora_new = nullptr) {
        llama_context * ctx_dft_state = draft_owns_state ? ctx_dft : nullptr;
        server_prompt_restore_timings restore_timings;
        const auto result = prompt_cache.load(prompt, tokens, ctx_tgt, ctx_dft_state, spec, id, excluded,
                                              &restore_timings, reuse_alignment, native_rollback_limit, lora_new);
        stats.cache_ram_restore_prepare_ms += restore_timings.prepare_us / 1000.0;
        stats.cache_ram_restore_commit_ms += restore_timings.commit_us / 1000.0;
        SLT_TRC(*this, "prompt cache load: %s\n", prompt_cache.last_reason.c_str());
        return result;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens) {
        const auto result = prompt_load_result(prompt_cache, tokens);
        return result == server_prompt_cache_result::hit || result == server_prompt_cache_result::unchanged;
    }

    // The caller already cleared the whole memory, including the remote
    // owner. Only reset the associated speculative/prompt bookkeeping here.
    void prompt_forget_memory() {
        common_speculative_set_state(spec, id, {});
        prompt_reset_after_memory_clear();
        just_restored = false;
        restored_logits.clear();
        logits_last.clear();
        logits_last_n_tokens = -1;
        bootstrap_pending = false;
    }

    // A refused clear can leave local and remote ownership out of sync.
    bool prompt_cleanup_failed = false;

    bool prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        if (prompt_cleanup_failed) return false;
        bool cleared = false;
        try {
            cleared = mem.seq_rm(id, -1, -1);
        } catch (const std::exception & error) {
            SRV_ERR("prompt_clear: exception while clearing slot %d: %s\n", id, error.what());
        } catch (...) {
            SRV_ERR("prompt_clear: unknown exception while clearing slot %d\n", id);
        }
        if (!cleared) {
            SRV_ERR("prompt_clear: failed to clear memory for slot %d; keeping prompt bookkeeping\n", id);
            prompt_cleanup_failed = true;
            return false;
        }
        prompt_forget_memory();
        return true;
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    // Profit-controller state is retained per slot so measurements remain
    // attributable across compatible requests.
    server_adaptive_dm_state adaptive_dm;
    int64_t adaptive_cycle_start_us = 0;
    float adaptive_draft_ms = 0.0f;
    int32_t adaptive_requested_n_max = 0;
    int32_t adaptive_proposed_n = 0;
    int32_t adaptive_drafted_n = 0;
    float p_min = -1.0f;
    static constexpr int32_t dflash_deferred_rows_max = 32;
    int32_t dflash_deferred_rows = 0;
    llama_pos dflash_deferred_first_pos = -1;

    bool flush_dflash_features() {
        const int32_t count = std::exchange(dflash_deferred_rows, 0);
        if (count == 0) {
            return true;
        }
        const int32_t first_row = (int32_t) llama_n_batch(ctx_tgt) - dflash_deferred_rows_max;
        if (!common_speculative_dflash_inject_rows(spec, id, first_row, dflash_deferred_first_pos, count)) {
            prompt_clear();
            return false;
        }
        SLT_DBG(*this, "DFlash flushed %d deferred target rows\n", count);
        return true;
    }

    // Opt-in complete generation-cycle wall time. Retained across checkpoint
    // replay passes; emitted counts follow n_gen (including a stop/EOS token).
    int64_t mtp_cycle_start_us = 0;
    int64_t mtp_cycle_anchor = 0;
    uint64_t mtp_cycle_id = 0;
    uint32_t mtp_cycle_passes = 0;
    uint32_t mtp_cycle_nq = 0;
    uint32_t mtp_cycle_proposed = 0;
    uint32_t mtp_cycle_accepted = 0;

    void report_mtp_cycle(size_t committed, bool stopped) {
        if (mtp_cycle_start_us == 0) {
            return;
        }
        fprintf(stderr, "MTPCYCLE request=%d slot=%d cycle=%llu anchor=%lld tier=%s "
                "proposed=%u accepted_drafts=%u target_nq=%u passes=%u committed=%zu stopped=%d wall_us=%lld\n",
                task->id, id, (unsigned long long) mtp_cycle_id, (long long) mtp_cycle_anchor,
                position_split_p > 0 && mtp_cycle_anchor >= position_split_p ? "overflow" : "local",
                mtp_cycle_proposed, mtp_cycle_accepted, mtp_cycle_nq, mtp_cycle_passes, committed, int(stopped),
                (long long) (ggml_time_us() - mtp_cycle_start_us));
        mtp_cycle_start_us = 0;
    }

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;
        spec_guard_token = LLAMA_TOKEN_NULL;
        adaptive_cycle_start_us = 0;
        mtp_cycle_start_us = 0;

        n_prompt_tokens_cache = 0;
        n_prompt_tokens_lcp = 0;
        n_prompt_tokens_planned = 0;
        prompt_cache_metrics_pending = false;
        prompt_cache_source = "none";
        prompt_cache_reason = "none";
        bootstrap_pending = false;
        bootstrap_cold_fallback = false;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stop_detail    = "";
        p_min          = -1.0f;
        adaptive_proposed_n = 0;
        loop_guard.reset();
        loop_guard_interventions = 0;
        loop_guard_event = {};
        reasoning_output_tokens = 0;
        visible_output_tokens = 0;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_dists.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        // F5 per-token timing gate: read the env ONCE (function-local static) instead of
        // per request, so the per-request path stays allocation- and lookup-free.
        static const bool f5_per_token_timing = [] {
            const char * v = std::getenv("LLAMA_SERVER_F5_PER_TOKEN_TIMING");
            return v != nullptr && atoi(v) == 1;
        }();
        stats.f5_per_token_enabled = f5_per_token_timing;
        stats.f5_arm(ggml_time_us());
        n_accepted_per_pos.clear();

        n_predict_max = -1;
        n_ctx_reservation = 0;
        n_kv_reservation = 0;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // one-shot; never carry restored sidecar logits into a non-restore request.
        // NOTE: logits_last is deliberately NOT cleared here - it is the slot's running
        // "last sampled distribution" and must survive into the idle state so a subsequent
        // SLOT_SAVE can serialize it.
        restored_logits.clear();

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    bool uses_dflash() const {
        return task && std::find(
                task->params.speculative.types.begin(),
                task->params.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != task->params.speculative.types.end();
    }

    bool uses_draft_mtp() const {
        return task && std::find(
                task->params.speculative.types.begin(),
                task->params.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != task->params.speculative.types.end();
    }

    bool uses_adaptive_dflash() const {
        return (uses_dflash() || uses_draft_mtp()) && common_speculative_adaptive_dm_supported(spec);
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max(bool ctx_shift = false) const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts only if ctx_shift is enabled
        int n_draft_max = n_ctx - prompt.n_tokens() - (ctx_shift ? 2 : 1);

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        // LLAMA_MTP_POSITION_SPLIT=1 phase-1 fallback: the speculative verify
        // batch is the anchor plus the draft tokens, and with n_draft <=
        // n_rs_seq it is the protected recurrent window that the position
        // split rejects when it crosses P. Never generate a draft whose verify
        // would cross P: this step becomes a plain non-speculative decode of
        // the anchor, and drafting resumes once the anchor itself is at/above
        // P. The env is MTP-specific and the context refuses MTP+P without it,
        // so the gate is env + P + an active draft; deterministic and
        // fail-closed; P == 0 (or env off) is unchanged.
        if (n_draft_max > 0 && position_split_p > 0 && server_mtp_position_split_enabled()) {
            const int64_t limit = llama_position_split::spec_draft_limit_at_p(prompt.tokens.pos_next(), position_split_p);
            if (limit < n_draft_max) {
                const int clamped = int(std::min<int64_t>(n_draft_max, std::max<int64_t>(limit, 0)));
                if (clamped == 0) {
                    // The crossing step: no draft is generated, the anchor
                    // decodes alone (non-speculative). Once per P crossing, so
                    // an INFO line is the deterministic E2E evidence.
                    SLT_INF(*this, "MTP position-split fallback: anchor pos=%d at P=%u would cross the split; decoding this step non-speculatively (draft %d -> 0)\n",
                            prompt.tokens.pos_next(), position_split_p, n_draft_max);
                } else {
                    SLT_DBG(*this, "MTP position-split fallback: anchor pos=%d at P=%u limits draft %d -> %d\n",
                            prompt.tokens.pos_next(), position_split_p, n_draft_max, clamped);
                }
                n_draft_max = clamped;
            }
        }

        // The target context validates this experiment as non-SWA Qwen35
        // KVarN. Without the exact overlay, sealing a record after the first
        // query can change that earlier query's stage representation. Keep the upstream
        // draft/verify flow and only shorten this step's proposal budget.
        const char * target_tail = std::getenv("LLAMA_KVARN_EXPERIMENTAL_TARGET_TAIL");
        const bool uses_mtp = std::find(task->params.speculative.types.begin(),
                task->params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) !=
                task->params.speculative.types.end();
        if (n_draft_max > 0 && uses_mtp && target_tail && std::strcmp(target_tail, "0") == 0) {
            const int64_t limit = llama_position_split::spec_draft_limit_before_kvarn_seal(
                    prompt.tokens.pos_next(), position_split_p, llama_n_seq_max(ctx_tgt));
            if (limit < n_draft_max) {
                const int clamped = int(std::max<int64_t>(0, limit));
                SLT_DBG(*this, "MTP target tail0 seal guard: anchor=%d P=%u limits draft %d -> %d\n",
                        prompt.tokens.pos_next(), position_split_p, n_draft_max, clamped);
                n_draft_max = clamped;
            }
        }
        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    int get_adaptive_base_n_max() const {
        return std::min(common_speculative_n_max(&task->params.speculative), common_speculative_n_max(spec));
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            if (dflash_shadow_trace_enabled()) {
                dflash_shadow_trace({{"event", "end"}, {"request", task->id}, {"slot", id},
                    {"generated", stats.n_gen}, {"truncated", truncated}});
            }

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            if (!prompt_cleanup_failed && (clear_context_on_release || task->is_child() || task->is_stateless() || audio_stream ||
                    task->type == SERVER_TASK_TYPE_TTS || task->type == SERVER_TASK_TYPE_REALTIME)) {
                (void) prompt_clear(); // failure quarantines this slot before its next assignment
            }

            if (!flush_dflash_features()) {
                SLT_ERR(*this, "%s", "failed to flush deferred draft features; clearing prompt cache\n");
            }
            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

server_slot_stats get_stats() const {
        server_slot_stats result = stats;
        result.cache_lcp_n         = n_prompt_tokens_lcp;
        result.cache_planned_n     = n_prompt_tokens_planned;
        result.cache_reprocessed_n = stats.n_prompt_processed;
        result.cache_source         = prompt_cache_source;
        result.cache_reason         = prompt_cache_reason;
        return result;
    }
    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ctx_tgt ? ptask->tokens.detokenize(ctx_tgt, true) : "";
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    bool copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        if (!mem.seq_rm(other.id, -1, -1)) {
            SLT_ERR(*this, "copy_state_to: failed to clear child slot %d\n", other.id);
            return false;
        }
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.n_prompt_tokens_cache     = n_prompt_tokens_cache;
        other.n_prompt_tokens_processed = n_prompt_tokens_processed;
        other.n_prompt_tokens_lcp       = n_prompt_tokens_lcp;
        other.n_prompt_tokens_planned   = n_prompt_tokens_planned;
        other.prompt_cache_source       = prompt_cache_source;
        other.prompt_cache_reason       = prompt_cache_reason;
        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
        return true;
    }
};

namespace {

// One explicit snapshot can coexist with the file bytes, decoded vectors,
// rollback copy, checkpoint copies and canonical comparison scratch. Reserve
// the complete peak against the global prompt-cache budget before reading or
// serializing so eviction and failure remain explicit.
static constexpr uint64_t ADAPTIVE_SLOT_WORKING_COPIES = 5;

struct adaptive_slot_cache_reservation {
    server_prompt_cache * cache = nullptr;
    size_t bytes = 0;

    bool acquire(server_prompt_cache * value, size_t amount, bool no_evict = false) {
        if (!value || !(no_evict ? value->reserve_transient_without_eviction(amount) :
                                   value->reserve_transient(amount))) {
            return !value;
        }
        cache = value;
        bytes = amount;
        return true;
    }

    ~adaptive_slot_cache_reservation() {
        if (cache) {
            cache->release_transient(bytes);
        }
    }
};

// On-demand reservation for the native trailer restore peak. The callback is
// invoked by llama_state_seq_load_file before the RKVK payload is allocated;
// ownership remains here until the restore transaction finishes.
struct native_slot_cache_reservation {
    server_prompt_cache * cache = nullptr;
    size_t bytes = 0;
    uint64_t hard_limit = 0;
    bool without_eviction = false;

    native_slot_cache_reservation(server_prompt_cache * value, uint64_t limit, bool no_evict = false)
        : cache(value), hard_limit(limit), without_eviction(no_evict) {}

    static bool reserve(void * user, size_t amount) {
        auto * self = static_cast<native_slot_cache_reservation *>(user);
        if (!self || !self->cache || amount == 0 ||
                self->bytes > self->hard_limit ||
                uint64_t(amount) > self->hard_limit - self->bytes ||
                amount > std::numeric_limits<size_t>::max() - self->bytes ||
                !(self->without_eviction ? self->cache->reserve_transient_without_eviction(amount) :
                                          self->cache->reserve_transient(amount))) {
            return false;
        }
        self->bytes += amount;
        return true;
    }

    ~native_slot_cache_reservation() {
        if (cache && bytes) {
            cache->release_transient(bytes);
        }
    }
};

// Explicit adaptive slot files are deliberately separate from the upstream
// sequence-state format: the latter has no model/configuration identity and
// cannot carry a draft or MTP implementation state.
static constexpr std::array<uint8_t, 8> ADAPTIVE_SLOT_MAGIC = {{
    'L', 'L', 'A', 'M', 'A', 'S', 'L', 'T'
}};
static constexpr uint32_t ADAPTIVE_SLOT_VERSION = 2;

class adaptive_slot_writer {
public:
    void reserve(size_t size) {
        data.reserve(size);
    }

    void raw(const void * ptr, size_t size) {
        if (size == 0) {
            return;
        }
        if (ptr == nullptr) {
            throw std::invalid_argument("adaptive slot writer received a null payload");
        }
        const auto * begin = static_cast<const uint8_t *>(ptr);
        data.insert(data.end(), begin, begin + size);
    }

    void u8(uint8_t value) {
        data.push_back(value);
    }

    void u32(uint32_t value) {
        for (int i = 0; i < 4; ++i) {
            data.push_back((uint8_t) (value >> (8*i)));
        }
    }

    void u64(uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            data.push_back((uint8_t) (value >> (8*i)));
        }
    }

    void i32(int32_t value) { u32((uint32_t) value); }
    void i64(int64_t value) { u64((uint64_t) value); }

    void string(const std::string & value) {
        u64(value.size());
        raw(value.data(), value.size());
    }

    void bytes(const std::vector<uint8_t> & value) {
        u64(value.size());
        raw(value.data(), value.size());
    }

    std::vector<uint8_t> finish() && {
        u64(XXH64(data.data(), data.size(), 0x534c4f5453544154ULL));
        return std::move(data);
    }

private:
    std::vector<uint8_t> data;
};

class adaptive_slot_reader {
public:
    adaptive_slot_reader(const uint8_t * data, size_t size) : data(data), size(size) {}

    void raw(void * dst, size_t count) {
        if (count > remaining()) {
            throw std::runtime_error("truncated adaptive slot snapshot");
        }
        if (count) {
            std::memcpy(dst, data + pos, count);
            pos += count;
        }
    }

    uint8_t u8() {
        uint8_t value = 0;
        raw(&value, sizeof(value));
        return value;
    }

    uint32_t u32() {
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            value |= (uint32_t) u8() << (8*i);
        }
        return value;
    }

    uint64_t u64() {
        uint64_t value = 0;
        for (int i = 0; i < 8; ++i) {
            value |= (uint64_t) u8() << (8*i);
        }
        return value;
    }

    int32_t i32() { return (int32_t) u32(); }
    int64_t i64() { return (int64_t) u64(); }

    std::string string(const char * label) {
        const uint64_t count = u64();
        if (count > remaining() || count > std::numeric_limits<size_t>::max()) {
            throw std::runtime_error(std::string("invalid adaptive slot ") + label + " length");
        }
        std::string value(reinterpret_cast<const char *>(data + pos), (size_t) count);
        pos += (size_t) count;
        return value;
    }

    std::vector<uint8_t> bytes(const char * label) {
        const uint64_t count = u64();
        if (count > remaining() || count > std::numeric_limits<size_t>::max()) {
            throw std::runtime_error(std::string("invalid adaptive slot ") + label + " length");
        }
        std::vector<uint8_t> value((size_t) count);
        raw(value.data(), value.size());
        return value;
    }

    size_t remaining() const { return size - pos; }
    bool done() const { return pos == size; }

private:
    const uint8_t * data;
    size_t size;
    size_t pos = 0;
};

struct adaptive_slot_checkpoint_blob {
    int64_t n_tokens = 0;
    int32_t id_task = -1;
    llama_pos pos_min = -1;
    llama_pos pos_max = -1;
    uint32_t flags_tgt = LLAMA_STATE_SEQ_FLAGS_NONE;
    uint32_t flags_dft = LLAMA_STATE_SEQ_FLAGS_NONE;
    uint64_t instance_tgt = 0;
    uint64_t instance_dft = 0;
    std::string layout_tgt;
    std::string layout_dft;
    std::array<llama_pos, 4> attention_tgt = {{-1, -1, -1, -1}};
    std::array<llama_pos, 4> attention_dft = {{-1, -1, -1, -1}};
    std::array<llama_pos, 8> retained_tgt = {{-1, -1, -1, -1, -1, -1, -1, -1}};
    std::array<llama_pos, 8> retained_dft = {{-1, -1, -1, -1, -1, -1, -1, -1}};
    uint32_t retained_count_tgt = UINT32_MAX;
    uint32_t retained_count_dft = UINT32_MAX;
    bool draft_base_valid = false;
    std::vector<uint8_t> data_tgt;
    std::vector<uint8_t> data_dft;
    std::vector<uint8_t> data_spec;
};

struct adaptive_slot_snapshot_blob {
    uint32_t profile = COMMON_CONTEXT_PROFILE_LONG;
    int32_t active_ctx = 0;
    int32_t ctx_size_mtp = 0;
    int32_t mtp_max_tokens = 0;
    int32_t long_ctx = 0;
    uint64_t model_instance = 0;
    // [TAG_ADAPTIVE_SLOT_OWNER] Capture-time mixed-KVarN ownership. A partial
    // payload replays only into the exact owner epoch/id it was serialized
    // under; a cross-profile transition can advance the epoch and re-create a
    // profile context with a fresh process-random owner id, so the restore
    // adopts these values before importing. Zero when the destination cache
    // carries no mixed state (standard q8_0/q4_0 layouts).
    uint64_t owner_epoch_tgt = 0;
    uint64_t owner_id_tgt = 0;
    uint64_t owner_epoch_dft = 0;
    uint64_t owner_id_dft = 0;
    std::string model_fingerprint;
    std::string layout_tgt;
    std::string layout_dft;
    llama_pos pos_tgt = -1;
    llama_pos pos_dft = -1;
    uint64_t n_tokens = 0;
    std::vector<uint8_t> tokens;
    std::vector<uint8_t> data_tgt;
    std::vector<uint8_t> data_dft;
    std::vector<uint8_t> data_spec;
    std::vector<adaptive_slot_checkpoint_blob> checkpoints;
    std::vector<float> logits;
    int32_t logits_n_tokens = -1;
};

// LONG, XLONG, XXLONG and XXXLONG are dual-purpose profiles: old snapshots may be target-only,
// while a newer profile can carry the resident MTP draft state.  Keep the wire
// profile IDs stable and infer the snapshot's mode from its payload.
static bool adaptive_slot_snapshot_carries_mtp(const adaptive_slot_snapshot_blob & snapshot) {
    if (snapshot.profile == COMMON_CONTEXT_PROFILE_MTP ||
            snapshot.profile == COMMON_CONTEXT_PROFILE_MTP_SHORT) {
        return true;
    }
    return (snapshot.profile == COMMON_CONTEXT_PROFILE_LONG ||
            snapshot.profile == COMMON_CONTEXT_PROFILE_XLONG ||
            snapshot.profile == COMMON_CONTEXT_PROFILE_XXLONG ||
            snapshot.profile == COMMON_CONTEXT_PROFILE_XXXLONG) &&
        (!snapshot.data_dft.empty() || !snapshot.data_spec.empty() || snapshot.pos_dft >= 0);
}

static uint64_t adaptive_slot_serialized_size(const adaptive_slot_snapshot_blob & snapshot);
static uint64_t adaptive_slot_snapshot_memory_bytes(const adaptive_slot_snapshot_blob & snapshot);

static void adaptive_slot_write_checkpoint(adaptive_slot_writer & writer,
        const adaptive_slot_checkpoint_blob & checkpoint) {
    writer.i64(checkpoint.n_tokens);
    writer.i32(checkpoint.id_task);
    writer.i32(checkpoint.pos_min);
    writer.i32(checkpoint.pos_max);
    writer.u32(checkpoint.flags_tgt);
    writer.u32(checkpoint.flags_dft);
    writer.u64(checkpoint.instance_tgt);
    writer.u64(checkpoint.instance_dft);
    writer.string(checkpoint.layout_tgt);
    writer.string(checkpoint.layout_dft);
    for (const llama_pos value : checkpoint.attention_tgt) { writer.i32(value); }
    for (const llama_pos value : checkpoint.attention_dft) { writer.i32(value); }
    for (const llama_pos value : checkpoint.retained_tgt) { writer.i32(value); }
    for (const llama_pos value : checkpoint.retained_dft) { writer.i32(value); }
    writer.u32(checkpoint.retained_count_tgt);
    writer.u32(checkpoint.retained_count_dft);
    writer.u8(checkpoint.draft_base_valid ? 1 : 0);
    writer.bytes(checkpoint.data_tgt);
    writer.bytes(checkpoint.data_dft);
    writer.bytes(checkpoint.data_spec);
}

static adaptive_slot_checkpoint_blob adaptive_slot_read_checkpoint(adaptive_slot_reader & reader) {
    adaptive_slot_checkpoint_blob checkpoint;
    checkpoint.n_tokens = reader.i64();
    checkpoint.id_task = reader.i32();
    checkpoint.pos_min = reader.i32();
    checkpoint.pos_max = reader.i32();
    checkpoint.flags_tgt = reader.u32();
    checkpoint.flags_dft = reader.u32();
    checkpoint.instance_tgt = reader.u64();
    checkpoint.instance_dft = reader.u64();
    checkpoint.layout_tgt = reader.string("checkpoint target layout");
    checkpoint.layout_dft = reader.string("checkpoint draft layout");
    for (auto & value : checkpoint.attention_tgt) { value = reader.i32(); }
    for (auto & value : checkpoint.attention_dft) { value = reader.i32(); }
    for (auto & value : checkpoint.retained_tgt) { value = reader.i32(); }
    for (auto & value : checkpoint.retained_dft) { value = reader.i32(); }
    checkpoint.retained_count_tgt = reader.u32();
    checkpoint.retained_count_dft = reader.u32();
    checkpoint.draft_base_valid = reader.u8() != 0;
    checkpoint.data_tgt = reader.bytes("checkpoint target state");
    checkpoint.data_dft = reader.bytes("checkpoint draft state");
    checkpoint.data_spec = reader.bytes("checkpoint MTP state");
    return checkpoint;
}

static std::vector<uint8_t> adaptive_slot_encode(const adaptive_slot_snapshot_blob & snapshot, size_t max_bytes) {
    const uint64_t wire_size = adaptive_slot_serialized_size(snapshot);
    if (wire_size > max_bytes || wire_size > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("adaptive slot snapshot exceeds the configured state budget (wire=" +
                std::to_string(wire_size) + ", max=" + std::to_string(max_bytes) + ")");
    }
    adaptive_slot_writer writer;
    writer.reserve((size_t) wire_size);
    writer.raw(ADAPTIVE_SLOT_MAGIC.data(), ADAPTIVE_SLOT_MAGIC.size());
    writer.u32(ADAPTIVE_SLOT_VERSION);
    writer.u32(snapshot.profile);
    writer.i32(snapshot.active_ctx);
    writer.i32(snapshot.ctx_size_mtp);
    writer.i32(snapshot.mtp_max_tokens);
    writer.i32(snapshot.long_ctx);
    writer.u64(snapshot.model_instance);
    writer.u64(snapshot.owner_epoch_tgt);
    writer.u64(snapshot.owner_id_tgt);
    writer.u64(snapshot.owner_epoch_dft);
    writer.u64(snapshot.owner_id_dft);
    writer.string(snapshot.model_fingerprint);
    writer.string(snapshot.layout_tgt);
    writer.string(snapshot.layout_dft);
    writer.i32(snapshot.pos_tgt);
    writer.i32(snapshot.pos_dft);
    writer.u64(snapshot.n_tokens);
    writer.bytes(snapshot.tokens);
    writer.bytes(snapshot.data_tgt);
    writer.bytes(snapshot.data_dft);
    writer.bytes(snapshot.data_spec);
    writer.u64(snapshot.checkpoints.size());
    for (const auto & checkpoint : snapshot.checkpoints) {
        adaptive_slot_write_checkpoint(writer, checkpoint);
    }
    auto result = std::move(writer).finish();
    if (result.size() != wire_size) {
        throw std::runtime_error("adaptive slot snapshot size calculation failed");
    }
    return result;
}

static uint64_t adaptive_slot_read_u64_tail(const uint8_t * data) {
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= (uint64_t) data[i] << (8*i);
    }
    return value;
}

static adaptive_slot_snapshot_blob adaptive_slot_decode(const std::vector<uint8_t> & file,
        size_t max_checkpoints, size_t max_decoded_bytes) {
    constexpr size_t ADAPTIVE_SLOT_MIN_SIZE = ADAPTIVE_SLOT_MAGIC.size() + sizeof(uint32_t) + sizeof(uint64_t);
    if (file.size() < ADAPTIVE_SLOT_MIN_SIZE) {
        throw std::runtime_error("legacy or truncated adaptive slot snapshot");
    }

    if (std::memcmp(file.data(), ADAPTIVE_SLOT_MAGIC.data(), ADAPTIVE_SLOT_MAGIC.size()) != 0) {
        throw std::runtime_error("legacy slot save file lacks adaptive snapshot identity");
    }

    const size_t payload_size = file.size() - sizeof(uint64_t);
    const uint64_t expected = adaptive_slot_read_u64_tail(file.data() + payload_size);
    const uint64_t actual = XXH64(file.data(), payload_size, 0x534c4f5453544154ULL);
    if (actual != expected) {
        throw std::runtime_error("adaptive slot snapshot checksum mismatch");
    }

    adaptive_slot_reader reader(file.data(), payload_size);
    std::array<uint8_t, ADAPTIVE_SLOT_MAGIC.size()> magic = {};
    reader.raw(magic.data(), magic.size());
    if (magic != ADAPTIVE_SLOT_MAGIC) {
        throw std::runtime_error("legacy slot save file lacks adaptive snapshot identity");
    }

    if (reader.u32() != ADAPTIVE_SLOT_VERSION) {
        throw std::runtime_error("unsupported adaptive slot snapshot version");
    }

    adaptive_slot_snapshot_blob snapshot;
    snapshot.profile = reader.u32();
    if (snapshot.profile != COMMON_CONTEXT_PROFILE_MTP &&
            snapshot.profile != COMMON_CONTEXT_PROFILE_LONG &&
            snapshot.profile != COMMON_CONTEXT_PROFILE_MTP_SHORT &&
            snapshot.profile != COMMON_CONTEXT_PROFILE_XLONG &&
            snapshot.profile != COMMON_CONTEXT_PROFILE_XXLONG &&
            snapshot.profile != COMMON_CONTEXT_PROFILE_XXXLONG) {
        throw std::runtime_error("invalid adaptive slot snapshot profile");
    }
    snapshot.active_ctx = reader.i32();
    snapshot.ctx_size_mtp = reader.i32();
    snapshot.mtp_max_tokens = reader.i32();
    snapshot.long_ctx = reader.i32();
    snapshot.model_instance = reader.u64();
    snapshot.owner_epoch_tgt = reader.u64();
    snapshot.owner_id_tgt = reader.u64();
    snapshot.owner_epoch_dft = reader.u64();
    snapshot.owner_id_dft = reader.u64();
    snapshot.model_fingerprint = reader.string("model identity");
    snapshot.layout_tgt = reader.string("target layout");
    snapshot.layout_dft = reader.string("draft layout");
    snapshot.pos_tgt = reader.i32();
    snapshot.pos_dft = reader.i32();
    snapshot.n_tokens = reader.u64();
    if (snapshot.n_tokens > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("adaptive slot snapshot token count is too large");
    }
    snapshot.tokens = reader.bytes("tokens");
    snapshot.data_tgt = reader.bytes("target state");
    snapshot.data_dft = reader.bytes("draft state");
    snapshot.data_spec = reader.bytes("MTP state");

    const uint64_t n_checkpoints = reader.u64();
    if (n_checkpoints > max_checkpoints || n_checkpoints > reader.remaining() || n_checkpoints > 1000000 ||
            n_checkpoints > max_decoded_bytes / sizeof(adaptive_slot_checkpoint_blob)) {
        throw std::runtime_error("invalid adaptive slot snapshot checkpoint count");
    }
    snapshot.checkpoints.reserve((size_t) n_checkpoints);
    for (uint64_t i = 0; i < n_checkpoints; ++i) {
        snapshot.checkpoints.push_back(adaptive_slot_read_checkpoint(reader));
    }
    if (!reader.done()) {
        throw std::runtime_error("trailing data in adaptive slot snapshot");
    }
    if (adaptive_slot_snapshot_memory_bytes(snapshot) > max_decoded_bytes) {
        throw std::runtime_error("adaptive slot snapshot exceeds the decoded state budget");
    }
    if (snapshot.tokens.size() % sizeof(llama_token) != 0 || snapshot.data_tgt.empty()) {
        throw std::runtime_error("adaptive slot snapshot has invalid target payload");
    }
    if (!snapshot.model_fingerprint.empty() && snapshot.layout_tgt.empty()) {
        throw std::runtime_error("adaptive slot snapshot has incomplete identity");
    }
    return snapshot;
}

static uint64_t adaptive_slot_saturating_add(uint64_t left, uint64_t right) {
    return left > std::numeric_limits<uint64_t>::max() - right
        ? std::numeric_limits<uint64_t>::max() : left + right;
}

static uint64_t adaptive_slot_saturating_mul(uint64_t left, uint64_t right) {
    return left != 0 && right > std::numeric_limits<uint64_t>::max() / left
        ? std::numeric_limits<uint64_t>::max() : left * right;
}

static size_t adaptive_slot_working_bytes(size_t max_file_bytes) {
    const uint64_t total = adaptive_slot_saturating_mul(
        (uint64_t) max_file_bytes, ADAPTIVE_SLOT_WORKING_COPIES);
    return (size_t) std::min<uint64_t>(total, std::numeric_limits<size_t>::max());
}

static uint64_t adaptive_slot_ceil_div(uint64_t value, uint64_t divisor) {
    return value == 0 ? 0 : (value - 1) / divisor + 1;
}

static uint64_t adaptive_slot_ram_budget(int32_t cache_ram_mib) {
    constexpr uint64_t MIB = 1024ULL * 1024ULL;
    constexpr uint64_t FALLBACK = 8ULL * 1024ULL * MIB;

    uint64_t configured = 0;
    if (cache_ram_mib > 0) {
        configured = adaptive_slot_saturating_mul((uint64_t) cache_ram_mib, MIB);
    }

    uint64_t available = FALLBACK;
    bool measured = false;
#ifndef _WIN32
#if defined(__linux__)
    // Free pages exclude reclaimable file cache. Reading a model or a saved
    // slot must not make an otherwise identical restore exceed its RAM budget.
    std::ifstream meminfo("/proc/meminfo");
    measured = server_slot_parse_mem_available(meminfo, available);
#endif
    if (!measured) {
        const long pages = sysconf(_SC_AVPHYS_PAGES);
        const long page_size = sysconf(_SC_PAGESIZE);
        if (pages > 0 && page_size > 0) {
            available = adaptive_slot_saturating_mul((uint64_t) pages, (uint64_t) page_size);
            measured = true;
        }
    }
#endif
    // Retain the quarter reserve and configured cap for either measurement.
    return server_slot_cap_ram_budget(available, configured, measured);
}

static uint64_t adaptive_slot_vector_storage(const std::vector<uint8_t> & value) {
    return value.capacity();
}

static uint64_t adaptive_slot_string_storage(const std::string & value) {
    return value.capacity();
}

static uint64_t adaptive_slot_snapshot_memory_bytes(const adaptive_slot_snapshot_blob & snapshot) {
    uint64_t total = sizeof(snapshot);
    const auto add = [&total](uint64_t value) {
        total = adaptive_slot_saturating_add(total, value);
    };
    add(adaptive_slot_string_storage(snapshot.model_fingerprint));
    add(adaptive_slot_string_storage(snapshot.layout_tgt));
    add(adaptive_slot_string_storage(snapshot.layout_dft));
    add(adaptive_slot_vector_storage(snapshot.tokens));
    add(adaptive_slot_vector_storage(snapshot.data_tgt));
    add(adaptive_slot_vector_storage(snapshot.data_dft));
    add(adaptive_slot_vector_storage(snapshot.data_spec));
    for (const auto & checkpoint : snapshot.checkpoints) {
        add(sizeof(checkpoint));
        add(adaptive_slot_string_storage(checkpoint.layout_tgt));
        add(adaptive_slot_string_storage(checkpoint.layout_dft));
        add(adaptive_slot_vector_storage(checkpoint.data_tgt));
        add(adaptive_slot_vector_storage(checkpoint.data_dft));
        add(adaptive_slot_vector_storage(checkpoint.data_spec));
    }
    return total;
}

static uint64_t adaptive_slot_wire_bytes(uint64_t size) {
    return adaptive_slot_saturating_add(8, size);
}

static uint64_t adaptive_slot_wire_string(uint64_t size) {
    return adaptive_slot_wire_bytes(size);
}

static uint64_t adaptive_slot_serialized_size(const adaptive_slot_snapshot_blob & snapshot) {
    uint64_t total = 8 + 4 + 4 + 4*4 + 8;
    const auto add = [&total](uint64_t value) {
        total = adaptive_slot_saturating_add(total, value);
    };
    // model_instance + the four capture-time mixed-KVarN ownership words
    add(32);
    add(adaptive_slot_wire_string(snapshot.model_fingerprint.size()));
    add(adaptive_slot_wire_string(snapshot.layout_tgt.size()));
    add(adaptive_slot_wire_string(snapshot.layout_dft.size()));
    add(4 + 4 + 8);
    add(adaptive_slot_wire_bytes(snapshot.tokens.size()));
    add(adaptive_slot_wire_bytes(snapshot.data_tgt.size()));
    add(adaptive_slot_wire_bytes(snapshot.data_dft.size()));
    add(adaptive_slot_wire_bytes(snapshot.data_spec.size()));
    add(8);
    for (const auto & checkpoint : snapshot.checkpoints) {
        // i64 token count, id/positions, two flag words and two instances.
        add(44);
        add(adaptive_slot_wire_string(checkpoint.layout_tgt.size()));
        add(adaptive_slot_wire_string(checkpoint.layout_dft.size()));
        add(96 + 4 + 4 + 1);
        add(adaptive_slot_wire_bytes(checkpoint.data_tgt.size()));
        add(adaptive_slot_wire_bytes(checkpoint.data_dft.size()));
        add(adaptive_slot_wire_bytes(checkpoint.data_spec.size()));
    }
    return adaptive_slot_saturating_add(total, 8);
}

// The file contains target/draft state plus up to n_ctx_checkpoints copies.  Use
// the live state/KV footprint to derive a conservative bound before allocating
// attacker-controlled bytes; the multiplier covers both profiles and metadata.
static size_t adaptive_slot_max_file_bytes(const server_slot & slot,
        llama_context * ctx_tgt, llama_context * ctx_dft,
        int32_t ctx_size_mtp_short, int32_t ctx_size_mtp, int32_t long_ctx,
        int32_t cache_ram_mib, int32_t n_ctx_checkpoints) {
    const uint64_t max_ctx = (uint64_t) std::max({ctx_size_mtp_short, ctx_size_mtp, long_ctx});
    const uint64_t active_ctx = (uint64_t) std::max(1u, ctx_tgt ? llama_n_ctx_seq(ctx_tgt) : 1u);
    uint64_t context_bytes = 0;
    uint64_t state_bytes = 0;
    for (llama_context * ctx : {ctx_tgt, ctx_dft}) {
        if (!ctx) {
            continue;
        }
        for (const auto & [unused, breakdown] : llama_get_memory_breakdown(ctx)) {
            context_bytes = adaptive_slot_saturating_add(context_bytes, breakdown.context);
        }
        state_bytes = adaptive_slot_saturating_add(
            state_bytes, llama_state_seq_get_size_ext(ctx, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
    }

    const uint64_t n_tokens = std::max<uint64_t>(1, slot.prompt.tokens.size());
    uint64_t bytes_per_token = adaptive_slot_ceil_div(state_bytes, n_tokens);
    bytes_per_token = std::max<uint64_t>(bytes_per_token,
        adaptive_slot_ceil_div(context_bytes, active_ctx));
    bytes_per_token = std::max<uint64_t>(bytes_per_token, sizeof(llama_token));

    const uint64_t checkpoint_count = n_ctx_checkpoints > 0 ? (uint64_t) n_ctx_checkpoints : 0;
    const uint64_t state_budget = adaptive_slot_saturating_mul(
        adaptive_slot_saturating_mul(bytes_per_token, max_ctx),
        adaptive_slot_saturating_add(checkpoint_count, 2));
    const uint64_t token_budget = adaptive_slot_saturating_mul(
        max_ctx, sizeof(llama_token) * 16ULL);
    const uint64_t limit = adaptive_slot_saturating_add(
        adaptive_slot_saturating_add(state_budget, token_budget), 64ULL * 1024 * 1024);
    const uint64_t working_budget = adaptive_slot_ram_budget(cache_ram_mib);
    const uint64_t per_file = working_budget / ADAPTIVE_SLOT_WORKING_COPIES;
    return (size_t) std::min<uint64_t>(limit, per_file);
}

static std::vector<uint8_t> adaptive_slot_read_file(const std::string & filepath, size_t max_bytes) {
#ifndef _WIN32
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(filepath.c_str(), flags);
    if (fd < 0) {
        throw std::runtime_error("cannot open adaptive slot snapshot");
    }
    struct fd_guard {
        int fd;
        ~fd_guard() { if (fd >= 0) { ::close(fd); } }
    } guard { fd };

    struct stat status = {};
    if (::fstat(fd, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size < 0) {
        throw std::runtime_error("adaptive slot snapshot is not a regular file");
    }
    const uintmax_t file_size = (uintmax_t) status.st_size;
    if (file_size > max_bytes || file_size > (uintmax_t) std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("adaptive slot snapshot exceeds the configured state budget");
    }

    std::vector<uint8_t> file((size_t) file_size);
    size_t offset = 0;
    while (offset < file.size()) {
        const ssize_t count = ::read(fd, file.data() + offset, file.size() - offset);
        if (count > 0) {
            offset += (size_t) count;
        } else if (count < 0 && errno == EINTR) {
            continue;
        } else {
            throw std::runtime_error("cannot read adaptive slot snapshot");
        }
    }
    return file;
#else
    std::error_code status_error;
    const auto status = std::filesystem::status(filepath, status_error);
    if (status_error || !std::filesystem::is_regular_file(status)) {
        throw std::runtime_error("adaptive slot snapshot is not a regular file");
    }
    std::error_code size_error;
    const uintmax_t file_size = std::filesystem::file_size(filepath, size_error);
    if (size_error || file_size > max_bytes || file_size > (uintmax_t) std::numeric_limits<size_t>::max() ||
            file_size > (uintmax_t) std::numeric_limits<std::streamsize>::max()) {
        throw std::runtime_error("adaptive slot snapshot exceeds the configured state budget");
    }

    std::ifstream input(filepath, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open adaptive slot snapshot");
    }
    std::vector<uint8_t> file((size_t) file_size);
    if (!file.empty()) {
        input.read(reinterpret_cast<char *>(file.data()), (std::streamsize) file.size());
    }
    if (!input || input.gcount() != (std::streamsize) file.size()) {
        throw std::runtime_error("cannot read adaptive slot snapshot");
    }
    return file;
#endif
}

static size_t adaptive_slot_write_file(const std::string & filepath, const std::vector<uint8_t> & data) {
    const std::string temporary = filepath + ".tmp-" + std::to_string(ggml_time_us());
    try {
        {
            std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
            if (!output) {
                throw std::runtime_error("cannot create adaptive slot snapshot");
            }
            output.write(reinterpret_cast<const char *>(data.data()), (std::streamsize) data.size());
            output.flush();
            if (!output) {
                throw std::runtime_error("cannot write adaptive slot snapshot");
            }
        }

        std::error_code error;
        std::filesystem::rename(temporary, filepath, error);
        if (error) {
            throw std::runtime_error("cannot publish adaptive slot snapshot: " + error.message());
        }
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
    return data.size();
}

static adaptive_slot_checkpoint_blob adaptive_slot_capture_checkpoint(
        const common_prompt_checkpoint & source,
        llama_context * ctx_dft,
        int64_t evaluated,
        llama_pos pos_tgt) {
    adaptive_slot_checkpoint_blob checkpoint;
    checkpoint.n_tokens = source.n_tokens;
    checkpoint.id_task = source.id_task;
    checkpoint.pos_min = source.pos_min;
    checkpoint.pos_max = source.pos_max;
    checkpoint.flags_tgt = source.flags_tgt;
    checkpoint.flags_dft = source.flags_dft;
    checkpoint.instance_tgt = source.instance_tgt;
    checkpoint.instance_dft = source.instance_dft;
    checkpoint.layout_tgt = source.layout_tgt;
    checkpoint.layout_dft = source.layout_dft;
    checkpoint.attention_tgt = source.attention_tgt;
    checkpoint.attention_dft = source.attention_dft;
    checkpoint.retained_tgt = source.retained_tgt;
    checkpoint.retained_dft = source.retained_dft;
    checkpoint.retained_count_tgt = source.retained_count_tgt;
    checkpoint.retained_count_dft = source.retained_count_dft;
    checkpoint.draft_base_valid = source.draft_base_valid;
    checkpoint.data_tgt = source.data_tgt;

    if (ctx_dft && source.compatible_dft(ctx_dft) && source.n_tokens <= evaluated && source.pos_max <= pos_tgt) {
        checkpoint.data_dft = source.data_dft;
        checkpoint.data_spec = source.data_spec;
    } else {
        checkpoint.layout_dft.clear();
        checkpoint.instance_dft = 0;
        checkpoint.attention_dft = {{-1, -1, -1, -1}};
        checkpoint.retained_dft.fill(-1);
        checkpoint.retained_count_dft = UINT32_MAX;
        checkpoint.draft_base_valid = false;
    }
    return checkpoint;
}

// -------- durable context checkpoints sidecar (SLOT_SAVE/SLOT_RESTORE) --------
// A restored full/recurrent sequence cannot rewind: the checkpoint synthesized at
// restore time carries the restored live state as its payload, so a suffix
// removal below the anchor still needs a recurrent rollback the memory cannot do
// (n_rs_seq == 0) and falls back to a full re-prefill. Persist the genuine
// in-RAM checkpoints (captured during prefill/decode, when the state really was
// at the anchor) next to the state file and install them on restore instead. A
// missing, invalid or incompatible sidecar keeps the previous behavior.
static const std::array<uint8_t, 8> SLOT_CHECKPOINTS_MAGIC = {{'S', 'L', 'O', 'T', 'C', 'K', 'P', 'T'}};
static const uint32_t SLOT_CHECKPOINTS_VERSION = 4;

static std::string slot_checkpoints_sidecar_path(const std::string & state_path) {
    return state_path + ".ckpts";
}

static bool slot_checkpoints_write(const std::string & state_path,
        const std::vector<adaptive_slot_checkpoint_blob> & blobs,
        const std::vector<uint64_t> & blob_epochs, uint64_t owner_epoch,
        uint64_t owner_id) {
    if (blobs.empty() || blob_epochs.size() != blobs.size()) {
        return false;
    }
    try {
        adaptive_slot_writer writer;
        writer.raw(SLOT_CHECKPOINTS_MAGIC.data(), SLOT_CHECKPOINTS_MAGIC.size());
        writer.u32(SLOT_CHECKPOINTS_VERSION);
        writer.u64(owner_epoch); // save-time epoch (informational)
        writer.u64(owner_id);    // cache owner id the payloads are bound to
        writer.u64((uint64_t) blobs.size());
        for (size_t i = 0; i < blobs.size(); ++i) {
            writer.u64(blob_epochs[i]); // capture-time epoch of THIS payload
            adaptive_slot_write_checkpoint(writer, blobs[i]);
        }
        auto encoded = std::move(writer).finish();
        return adaptive_slot_write_file(state_path, encoded) == encoded.size();
    } catch (const std::exception &) {
        return false;
    }
}

static bool slot_checkpoints_read(const std::string & state_path, size_t max_bytes,
        std::vector<adaptive_slot_checkpoint_blob> & blobs, std::vector<uint64_t> & blob_epochs,
        uint64_t & owner_epoch, uint64_t & owner_id, std::string & error) {
    try {
        const auto file = adaptive_slot_read_file(state_path, max_bytes);
        if (file.size() < SLOT_CHECKPOINTS_MAGIC.size() + sizeof(uint64_t)) {
            throw std::runtime_error("checkpoint sidecar is truncated");
        }
        const size_t payload_size = file.size() - sizeof(uint64_t);
        const uint64_t expected = adaptive_slot_read_u64_tail(file.data() + payload_size);
        const uint64_t actual = XXH64(file.data(), payload_size, 0x534c4f5453544154ULL);
        if (actual != expected) {
            throw std::runtime_error("checkpoint sidecar checksum mismatch");
        }
        adaptive_slot_reader reader(file.data(), payload_size);
        std::array<uint8_t, SLOT_CHECKPOINTS_MAGIC.size()> magic = {};
        reader.raw(magic.data(), magic.size());
        if (magic != SLOT_CHECKPOINTS_MAGIC) {
            throw std::runtime_error("checkpoint sidecar has no identity");
        }
        if (reader.u32() != SLOT_CHECKPOINTS_VERSION) {
            throw std::runtime_error("unsupported checkpoint sidecar version");
        }
        owner_epoch = reader.u64();
        owner_id = reader.u64();
        const uint64_t count = reader.u64();
        if (count == 0 || count > 64 || count > reader.remaining()) {
            throw std::runtime_error("invalid checkpoint sidecar count");
        }
        blobs.clear();
        blob_epochs.clear();
        blobs.reserve((size_t) count);
        blob_epochs.reserve((size_t) count);
        for (uint64_t i = 0; i < count; ++i) {
            blob_epochs.push_back(reader.u64());
            blobs.push_back(adaptive_slot_read_checkpoint(reader));
        }
        if (!reader.done()) {
            throw std::runtime_error("trailing data in checkpoint sidecar");
        }
        return true;
    } catch (const std::exception & err) {
        error = err.what();
        return false;
    }
}

// Reversible replacement for an explicitly requested legacy slot file. The
// caller holds the exclusive store lock for the whole save. Only a state that
// is positively local (a checksummed LLAMASLT envelope or a raw qsgg sequence
// with no RKVK trailer) plus content-validated .logits/.ckpts sidecars may be
// moved aside. .meta is a legacy auto-cache index and .ckpt has no current
// writer, so both remain unknown and block replacement. The old bytes are
// restored on every failure before commit; a cleanup failure after commit is
// reported but never rolls back a successful publication.
class legacy_publication_guard {
public:
    legacy_publication_guard(std::string path, server_route_state_store_lock * store)
        : path_(std::move(path)), store_(store) {}

    ~legacy_publication_guard() {
        if (prepared_ && !committed_ && !rolled_back_) {
            rollback();
        }
    }

    bool prepare(int32_t n_vocab, std::string & error) {
        namespace fs = std::filesystem;
        if (!store_ || !store_->owns_exclusive_for(path_) || path_.empty()) {
            error = "slot state store lock is not held";
            return false;
        }
        const fs::path destination(path_);
        const fs::path directory = destination.parent_path().empty() ? fs::path(".") : destination.parent_path();
        if (destination.filename().empty()) {
            error = "invalid slot destination";
            return false;
        }
        if (server_slot_path_collision::has_unresolved_staging(path_)) {
            error = "unresolved slot publication staging requires explicit recovery";
            return false;
        }
        const std::string name = destination.filename().string();
        for (const char * suffix : {".logits", ".meta", ".ckpt", ".ckpts"}) {
            const std::string ending(suffix);
            if (name.size() > ending.size() &&
                    name.compare(name.size() - ending.size(), ending.size(), ending) == 0 &&
                    path_exists(path_.substr(0, path_.size() - ending.size()))) {
                error = "slot destination aliases an existing snapshot sidecar";
                return false;
            }
        }

        items_[0].path = path_;
        items_[1].path = path_ + ".logits";
        items_[2].path = path_ + ".ckpts";
        bool have_state = false;
        for (auto & item : items_) {
            std::error_code ec;
            const auto status = fs::symlink_status(fs::u8path(item.path), ec);
            if (ec == std::errc::no_such_file_or_directory ||
                    (!ec && status.type() == fs::file_type::not_found)) {
                continue;
            }
            if (ec || fs::is_symlink(status) || !fs::is_regular_file(status)) {
                error = "slot publication component is not a regular file";
                return false;
            }
            item.existed = true;
        }
        for (const char * suffix : {".meta", ".ckpt"}) {
            if (path_exists(path_ + suffix)) {
                error = std::string("slot publication refuses unverified ") + suffix + " sidecar";
                return false;
            }
        }
        have_state = items_[0].existed;
        if (!have_state) {
            if (items_[1].existed || items_[2].existed) {
                error = "slot sidecar exists without a state file";
                return false;
            }
            prepared_ = true; // nothing to stage; rollback still removes new files
            return true;
        }
        uint64_t state_tokens = 0;
        try {
            const auto file = server_route_state_read(path_, UINT64_MAX, 1u << 20, false, store_);
            if (file.has_native_remote_marker && !file.native_remote &&
                    !file.tokens.empty() && file.tokens.size() <= UINT32_MAX) {
                state_tokens = file.tokens.size();
            }
        } catch (const std::exception &) {
        }
        if (!state_tokens &&
                !server_legacy_slot::is_proven_local(path_, UINT64_MAX, nullptr, &state_tokens)) {
            uint32_t sequence_tokens = 0;
            if (!server_legacy_slot::is_local_sequence(path_, UINT64_MAX, &sequence_tokens)) {
                error = "existing slot state is not proven local or contains a native RKVK payload";
                return false;
            }
            state_tokens = sequence_tokens;
        }
        if (!state_tokens || state_tokens > UINT32_MAX) {
            error = "existing slot state token count is unavailable";
            return false;
        }
        // Block a live restore/publication reader for this stripe before the
        // old pathname is moved. The store lock alone does not freeze readers.
        lease_ = std::make_unique<server_route_state_lease>(path_, server_route_state_lock_mode::eviction);
        if (!lease_->acquired()) {
            error = "existing slot state has a live reader";
            return false;
        }
        if (items_[1].existed) {
            if (!slot_logits_validate(path_, n_vocab, (uint32_t) state_tokens)) {
                error = "existing .logits sidecar does not match the local state";
                return false;
            }
        }
        if (items_[2].existed) {
            std::vector<adaptive_slot_checkpoint_blob> blobs;
            std::vector<uint64_t> epochs;
            uint64_t owner_epoch = 0;
            uint64_t owner_id = 0;
            std::string parse_error;
            if (!slot_checkpoints_read(items_[2].path, 4ULL * 1024 * 1024 * 1024,
                    blobs, epochs, owner_epoch, owner_id, parse_error)) {
                error = "existing .ckpts sidecar is invalid: " + parse_error;
                return false;
            }
        }

        static std::atomic<uint64_t> nonce{0};
        for (unsigned attempt = 0; attempt < 128 && stage_.empty(); ++attempt) {
            std::error_code ec;
            const auto candidate = directory / (".legacy-slot-stage-" +
                    std::to_string((uint64_t) std::chrono::steady_clock::now().time_since_epoch().count()) +
                    "-" + std::to_string(nonce.fetch_add(1)));
            if (fs::create_directory(candidate, ec)) {
                stage_ = candidate.string();
            } else if (ec && ec != std::errc::file_exists) {
                error = "cannot create slot publication stage: " + ec.message();
                return false;
            }
        }
        if (stage_.empty()) {
            error = "cannot create a unique slot publication stage";
            return false;
        }
        prepared_ = true;
        const std::array<const char *, 3> backups = {{"state.bak", "logits.bak", "ckpts.bak"}};
        try {
            for (size_t i = 0; i < items_.size(); ++i) {
                if (!items_[i].existed) {
                    continue;
                }
                items_[i].backup = (fs::path(stage_) / backups[i]).string();
                rename_absent(items_[i].path, items_[i].backup);
                items_[i].moved = true;
            }
        } catch (const std::exception & err) {
            error = err.what();
            rollback();
            return false;
        }
        replacing_ = true;
        return true;
    }

    bool replacing() const { return replacing_; }

    void commit() {
        namespace fs = std::filesystem;
        if (committed_) {
            return;
        }
        committed_ = true;
        bool ok = true;
        for (auto & item : items_) {
            if (!item.moved) {
                continue;
            }
            std::error_code ec;
            fs::remove(fs::u8path(item.backup), ec);
            if (ec) {
                ok = false;
            } else {
                item.moved = false;
            }
        }
        if (!stage_.empty()) {
            std::error_code ec;
            fs::remove(fs::u8path(stage_), ec);
            if (ec) {
                ok = false;
            }
        }
        if (!ok) {
            SRV_WRN("slot publication committed but its rollback stage needs inspection: %s\n", stage_.c_str());
        }
    }

private:
    static bool path_exists(const std::string & path) {
        std::error_code ec;
        const auto status = std::filesystem::symlink_status(std::filesystem::u8path(path), ec);
        return !ec && status.type() != std::filesystem::file_type::not_found;
    }

    static void rename_absent(const std::string & from, const std::string & to) {
        if (path_exists(to)) {
            throw std::runtime_error("slot publication backup destination already exists");
        }
        std::error_code ec;
        std::filesystem::rename(std::filesystem::u8path(from), std::filesystem::u8path(to), ec);
        if (ec) {
            throw std::runtime_error("slot publication backup failed: " + ec.message());
        }
    }

    void rollback() noexcept {
        namespace fs = std::filesystem;
        if (rolled_back_) {
            return;
        }
        rolled_back_ = true;
        bool ok = true;
        for (auto & item : items_) {
            std::error_code ec;
            const auto status = std::filesystem::symlink_status(std::filesystem::u8path(item.path), ec);
            if (!ec && status.type() != std::filesystem::file_type::not_found) {
                if (std::filesystem::is_symlink(status) || std::filesystem::is_regular_file(status)) {
                    std::filesystem::remove(std::filesystem::u8path(item.path), ec);
                    if (ec) {
                        ok = false;
                    }
                } else {
                    ok = false;
                }
            } else if (ec && ec != std::errc::no_such_file_or_directory) {
                ok = false;
            }
            if (item.moved) {
                if (path_exists(item.path)) {
                    ok = false;
                    continue;
                }
                std::error_code restore_ec;
                std::filesystem::rename(std::filesystem::u8path(item.backup),
                        std::filesystem::u8path(item.path), restore_ec);
                if (restore_ec) {
                    ok = false;
                } else {
                    item.moved = false;
                }
            }
        }
        if (ok && !stage_.empty()) {
            std::error_code ec;
            std::filesystem::remove(std::filesystem::u8path(stage_), ec);
            if (ec) {
                ok = false;
            }
        }
        if (!ok) {
            SRV_WRN("slot publication rollback is incomplete; inspect %s before another save\n", stage_.c_str());
        }
    }

    struct item {
        std::string path;
        std::string backup;
        bool existed = false;
        bool moved = false;
    };
    std::string path_;
    server_route_state_store_lock * store_ = nullptr;
    std::unique_ptr<server_route_state_lease> lease_;
    std::array<item, 3> items_{};
    std::string stage_;
    bool prepared_ = false;
    bool replacing_ = false;
    bool committed_ = false;
    bool rolled_back_ = false;
};

static adaptive_slot_snapshot_blob adaptive_slot_capture(
        const server_slot & slot,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        common_speculative * spec,
        const server_model_identity & identity,
        common_context_profile profile,
        int32_t ctx_size_mtp,
        int32_t mtp_max_tokens,
        int32_t long_ctx,
        size_t max_bytes,
        bool include_checkpoints = true) {
    if (!ctx_tgt || slot.prompt.tokens.empty()) {
        throw std::runtime_error("cannot save an empty adaptive slot");
    }

    llama_synchronize(ctx_tgt);
    if (ctx_dft) { llama_synchronize(ctx_dft); }

    adaptive_slot_snapshot_blob snapshot;
    const auto ensure_budget = [&](uint64_t extra) {
        const uint64_t used = adaptive_slot_snapshot_memory_bytes(snapshot);
        if (used > max_bytes || extra > max_bytes - used) {
            throw std::runtime_error("adaptive slot snapshot exceeds the configured state budget (used=" +
                    std::to_string(used) + ", extra=" + std::to_string(extra) +
                    ", max=" + std::to_string(max_bytes) + ")");
        }
    };
    snapshot.profile = (uint32_t) profile;
    snapshot.active_ctx = slot.n_ctx;
    snapshot.ctx_size_mtp = ctx_size_mtp;
    snapshot.mtp_max_tokens = mtp_max_tokens;
    snapshot.long_ctx = long_ctx;
    snapshot.model_fingerprint = identity.fingerprint();
    snapshot.layout_tgt = common_prompt_cache_layout(ctx_tgt);
    snapshot.layout_dft = ctx_dft ? common_prompt_cache_layout(ctx_dft) : "";
    snapshot.model_instance = llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt)).model_instance;
    // [TAG_ADAPTIVE_SLOT_OWNER] Stamp the mixed-KVarN ownership this payload is
    // bound to so a later restore into a transitioned profile context can adopt
    // it before importing.
    snapshot.owner_epoch_tgt = llama_kvarn_state_owner_epoch_seq(ctx_tgt, slot.id);
    snapshot.owner_id_tgt    = llama_kvarn_state_owner_id_seq(ctx_tgt, slot.id);
    if (ctx_dft) {
        snapshot.owner_epoch_dft = llama_kvarn_state_owner_epoch_seq(ctx_dft, slot.id);
        snapshot.owner_id_dft    = llama_kvarn_state_owner_id_seq(ctx_dft, slot.id);
    }

    snapshot.pos_tgt = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
    if (snapshot.pos_tgt < 0) {
        throw std::runtime_error("adaptive slot target state is empty");
    }
    const size_t evaluated = slot.prompt.tokens.size_up_to_pos(snapshot.pos_tgt + 1);
    if (!evaluated || slot.prompt.tokens.pos_next(evaluated) != snapshot.pos_tgt + 1) {
        throw std::runtime_error("adaptive slot tokens do not cover target state");
    }
    snapshot.n_tokens = evaluated;

    server_tokens tokens = slot.prompt.tokens.clone_for_cache();
    tokens.keep_first(evaluated);
    std::vector<char> packed = tokens.serialize();
    ensure_budget(adaptive_slot_saturating_mul(packed.size(), 2));
    snapshot.tokens.assign(reinterpret_cast<const uint8_t *>(packed.data()),
            reinterpret_cast<const uint8_t *>(packed.data()) + packed.size());
    std::vector<char>().swap(packed);

    const size_t n_tgt = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
    ensure_budget(n_tgt);
    snapshot.data_tgt.resize(n_tgt);
    if (!n_tgt || llama_state_seq_get_data_ext(ctx_tgt, snapshot.data_tgt.data(), n_tgt, slot.id,
            LLAMA_STATE_SEQ_FLAGS_NONE) != n_tgt) {
        throw std::runtime_error("adaptive slot target serialization failed");
    }

    if (ctx_dft) {
        snapshot.pos_dft = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot.id);
        const size_t n_dft = llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        ensure_budget(n_dft);
        snapshot.data_dft.resize(n_dft);
        if (n_dft && llama_state_seq_get_data_ext(ctx_dft, snapshot.data_dft.data(), n_dft, slot.id,
                LLAMA_STATE_SEQ_FLAGS_NONE) != n_dft) {
            throw std::runtime_error("adaptive slot draft serialization failed");
        }
        common_speculative_get_state(spec, slot.id, snapshot.data_spec);
        ensure_budget(0);
    }

    if (include_checkpoints) {
        for (const auto & checkpoint : slot.prompt.checkpoints) {
            if (!checkpoint || !checkpoint->host_only() || !checkpoint->compatible_tgt(ctx_tgt) ||
                    checkpoint->data_tgt.empty() || checkpoint->n_tokens > (int64_t) evaluated ||
                    checkpoint->pos_max > snapshot.pos_tgt) {
                continue;
            }
            const uint64_t checkpoint_bytes = adaptive_slot_saturating_add(
                sizeof(adaptive_slot_checkpoint_blob),
                adaptive_slot_saturating_add(checkpoint->layout_tgt.capacity(), checkpoint->layout_dft.capacity()));
            const uint64_t checkpoint_data = adaptive_slot_saturating_add(
                checkpoint->data_tgt.capacity(), adaptive_slot_saturating_add(
                    checkpoint->data_dft.capacity(), checkpoint->data_spec.capacity()));
            ensure_budget(adaptive_slot_saturating_add(checkpoint_bytes, checkpoint_data));
            snapshot.checkpoints.push_back(adaptive_slot_capture_checkpoint(
                *checkpoint, ctx_dft, evaluated, snapshot.pos_tgt));
            ensure_budget(0);
        }
    }
    if (!slot.logits_last.empty() && slot.logits_last_n_tokens == (int32_t) evaluated) {
        snapshot.logits = slot.logits_last;
        snapshot.logits_n_tokens = slot.logits_last_n_tokens;
    }
    return snapshot;
}

static std::shared_ptr<common_prompt_checkpoint> adaptive_slot_make_checkpoint(
        const adaptive_slot_checkpoint_blob & source,
        const adaptive_slot_snapshot_blob & snapshot,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        const server_tokens & tokens,
        llama_seq_id seq_id, bool & dropped) {
    const auto valid_bounds = [](const auto & bounds) {
        for (size_t i = 0; i < bounds.size(); i += 2) {
            const auto begin = bounds[i];
            const auto end = bounds[i + 1];
            if ((begin < 0) != (end < 0) || (begin >= 0 && end < begin)) {
                return false;
            }
        }
        return true;
    };
    const bool valid_flags = (source.flags_tgt | source.flags_dft) & ~LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    const bool has_draft = !source.data_dft.empty();
    const bool has_carry = !source.data_spec.empty();
    const bool token_position_match = source.pos_max < std::numeric_limits<llama_pos>::max() &&
        (size_t) source.n_tokens == tokens.size_up_to_pos(source.pos_max + 1);
    if (source.n_tokens <= 0 || source.n_tokens > (int64_t) snapshot.n_tokens || source.pos_min < 0 ||
            source.pos_max < source.pos_min || source.pos_max >= snapshot.pos_tgt || source.data_tgt.empty() ||
            !token_position_match || source.flags_tgt != LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY ||
            valid_flags || source.flags_tgt & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE ||
            source.flags_dft & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE ||
            (has_draft != has_carry) || (!has_draft && (source.flags_dft != LLAMA_STATE_SEQ_FLAGS_NONE ||
                                                        !source.layout_dft.empty() || source.draft_base_valid)) ||
            (has_draft && source.flags_dft != LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
            (source.retained_count_tgt != UINT32_MAX && source.retained_count_tgt > 4) ||
            (source.retained_count_dft != UINT32_MAX && source.retained_count_dft > 4) ||
            !valid_bounds(source.attention_tgt) || !valid_bounds(source.attention_dft) ||
            !valid_bounds(source.retained_tgt) || !valid_bounds(source.retained_dft) ||
            (source.draft_base_valid && (source.data_dft.empty() || source.data_spec.empty())) ||
            !common_prompt_cache_layout_reusable(source.layout_tgt, common_prompt_cache_layout(ctx_tgt))) {
        dropped = true;
        return nullptr;
    }

    auto checkpoint = std::make_shared<common_prompt_checkpoint>();
    checkpoint->n_tokens = source.n_tokens;
    checkpoint->id_task = source.id_task;
    // [TAG_CHECKPOINT_OWNER_ADOPT] The source blobs were captured under the
    // snapshot's owners, which the caller adopted into this context before the
    // full-state import; stamp the same values so the checkpoints remain
    // replayable after cross-profile transitions.
    checkpoint->owner_epoch = llama_kvarn_state_owner_epoch_seq(ctx_tgt, seq_id);
    checkpoint->owner_id    = llama_kvarn_state_owner_id_seq(ctx_tgt, seq_id);
    checkpoint->pos_min = source.pos_min;
    checkpoint->pos_max = source.pos_max;
    checkpoint->flags_tgt = source.flags_tgt;
    checkpoint->model_tgt = llama_get_model(ctx_tgt);
    checkpoint->instance_tgt = llama_model_mtp_weights_get_info(checkpoint->model_tgt).model_instance;
    checkpoint->layout_tgt = common_prompt_cache_layout(ctx_tgt);
    checkpoint->attention_tgt = source.attention_tgt;
    checkpoint->retained_tgt = source.retained_tgt;
    checkpoint->retained_count_tgt = source.retained_count_tgt;
    checkpoint->data_tgt = source.data_tgt;

    const bool is_mtp_snapshot = adaptive_slot_snapshot_carries_mtp(snapshot);
    if (ctx_dft && is_mtp_snapshot && has_draft &&
            common_prompt_cache_layout_reusable(source.layout_dft, common_prompt_cache_layout(ctx_dft))) {
        checkpoint->flags_dft = source.flags_dft;
        checkpoint->model_dft = llama_get_model(ctx_dft);
        checkpoint->instance_dft = llama_model_mtp_weights_get_info(checkpoint->model_dft).model_instance;
        checkpoint->layout_dft = common_prompt_cache_layout(ctx_dft);
        checkpoint->attention_dft = source.attention_dft;
        checkpoint->retained_dft = source.retained_dft;
        checkpoint->retained_count_dft = source.retained_count_dft;
        checkpoint->draft_base_valid = source.draft_base_valid;
        checkpoint->data_dft = source.data_dft;
        checkpoint->data_spec = source.data_spec;
    } else if (has_draft) {
        dropped = true;
        return nullptr;
    }
    return checkpoint;
}

// [TAG_CHECKPOINT_OWNER_ADOPT] A partial checkpoint payload replays only into
// the exact mixed-KVarN owner epoch/id it was captured under. A profile switch
// re-creates the destination context with a fresh process-random owner id and
// an advanced epoch, so adopt the capture-time values before the replay. The
// fine-grained payload validation still fails closed on any mismatch.
static void adopt_checkpoint_owner(llama_context * ctx, llama_seq_id seq_id, bool position_split, bool restored_full, const common_prompt_checkpoint & checkpoint, const char * label) {
    if (!ctx || checkpoint.owner_epoch == 0 ||
            !server_prefix_checkpoint_policy::may_adopt_owner(position_split, restored_full)) {
        return;
    }
    const uint64_t id_now = llama_kvarn_state_owner_id_seq(ctx, seq_id);
    if (checkpoint.owner_id != 0 && id_now != 0 && checkpoint.owner_id != id_now) {
        if (llama_kvarn_adopt_state_owner_id_seq(ctx, seq_id, checkpoint.owner_id)) {
            SRV_INF("adopted checkpoint %s owner id %llu (was %llu)\n", label,
                    (unsigned long long) checkpoint.owner_id, (unsigned long long) id_now);
        }
    }
    const uint64_t epoch_now = llama_kvarn_state_owner_epoch_seq(ctx, seq_id);
    if (epoch_now != 0 && checkpoint.owner_epoch != epoch_now) {
        if (llama_kvarn_adopt_state_owner_epoch_seq(ctx, seq_id, checkpoint.owner_epoch)) {
            SRV_INF("adopted checkpoint %s lineage epoch %llu (was %llu)\n", label,
                    (unsigned long long) checkpoint.owner_epoch, (unsigned long long) epoch_now);
        }
    }
}

static bool adaptive_slot_restore(
        const adaptive_slot_snapshot_blob & snapshot,
        server_slot & slot,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        common_speculative * spec,
        std::string & error) {
    if (!ctx_tgt || !common_prompt_cache_layout_reusable(snapshot.layout_tgt, common_prompt_cache_layout(ctx_tgt))) {
        error = "adaptive slot snapshot target layout differs";
        return false;
    }
    if (snapshot.pos_tgt < 0 || snapshot.n_tokens == 0 ||
            snapshot.n_tokens > (uint64_t) llama_n_ctx_seq(ctx_tgt) ||
            snapshot.pos_tgt >= (llama_pos) llama_n_ctx_seq(ctx_tgt)) {
        error = "adaptive slot snapshot does not fit destination context";
        return false;
    }
    if (snapshot.pos_dft < -1 || (ctx_dft && snapshot.pos_dft >= (llama_pos) llama_n_ctx_seq(ctx_dft))) {
        error = "adaptive slot snapshot draft position does not fit destination context";
        return false;
    }
    if (snapshot.tokens.size() % sizeof(llama_token) != 0) {
        error = "adaptive slot snapshot token payload is malformed";
        return false;
    }

    server_prompt candidate;
    try {
        llama_tokens packed(snapshot.tokens.size() / sizeof(llama_token));
        if (!snapshot.tokens.empty()) {
            std::memcpy(packed.data(), snapshot.tokens.data(), snapshot.tokens.size());
        }
        candidate.tokens = server_tokens::deserialize(packed, slot.mctx != nullptr);
        if (candidate.tokens.size() != snapshot.n_tokens || !candidate.tokens.validate(ctx_tgt) ||
                snapshot.pos_tgt == std::numeric_limits<llama_pos>::max() ||
                candidate.tokens.pos_next() != snapshot.pos_tgt + 1) {
            error = "adaptive slot snapshot tokens are invalid";
            return false;
        }

    } catch (const std::bad_alloc &) {
        error = "adaptive slot snapshot allocation failed";
        return false;
    } catch (const std::exception & exception) {
        error = exception.what();
        return false;
    }

    const bool destination_mtp = ctx_dft != nullptr;
    const bool snapshot_mtp = adaptive_slot_snapshot_carries_mtp(snapshot);
    if (snapshot_mtp != destination_mtp) {
        error = "adaptive slot snapshot profile does not match destination context";
        return false;
    }
    const bool complete_mtp = destination_mtp && snapshot_mtp &&
        !snapshot.data_dft.empty() && !snapshot.data_spec.empty();
    if (snapshot_mtp) {
        if (snapshot.data_dft.empty() != snapshot.data_spec.empty() ||
                (snapshot.data_dft.empty() && snapshot.pos_dft >= 0) ||
                (complete_mtp && snapshot.pos_dft != snapshot.pos_tgt)) {
            error = "adaptive slot snapshot MTP state is incoherent";
            return false;
        }
    } else if (!snapshot.data_dft.empty() || !snapshot.data_spec.empty() || snapshot.pos_dft >= 0) {
        error = "adaptive slot snapshot long profile carries draft state";
        return false;
    }
    if (destination_mtp && snapshot_mtp && !snapshot.data_dft.empty() &&
            !common_prompt_cache_layout_reusable(snapshot.layout_dft, common_prompt_cache_layout(ctx_dft))) {
        error = "adaptive slot snapshot draft layout differs";
        return false;
    }

    // [TAG_ADAPTIVE_SLOT_OWNER] A partial payload replays only into the exact
    // mixed-KVarN owner epoch/id it was serialized under. A cross-profile
    // transition (switch_adapt) can advance the epoch (sequence clears) and
    // re-create a profile context with a fresh process-random owner id, which
    // made every transitioned restore fail with "partial snapshot owner/epoch
    // mismatch" and cold-prefill the whole prompt. Adopt the capture-time
    // values exactly like the durable disk-checkpoint and handoff restores do;
    // the state import keeps its fine-grained cell/reference validation, so a
    // stale payload still fails closed to the cold-prefill fallback.
    const auto adopt_snapshot_owner = [&](llama_context * ctx, uint64_t owner_id, uint64_t owner_epoch,
            const char * label) -> bool {
        if (!ctx || (owner_id == 0 && owner_epoch == 0)) {
            return true;
        }
        const uint64_t id_now = llama_kvarn_state_owner_id_seq(ctx, slot.id);
        if (owner_id != 0 && id_now != 0 && owner_id != id_now) {
            if (!llama_kvarn_adopt_state_owner_id_seq(ctx, slot.id, owner_id)) {
                error = std::string("adaptive slot ") + label + " owner id is not adoptable";
                return false;
            }
        }
        const uint64_t epoch_now = llama_kvarn_state_owner_epoch_seq(ctx, slot.id);
        if (owner_epoch != 0 && epoch_now != 0 && owner_epoch != epoch_now) {
            if (!llama_kvarn_adopt_state_owner_epoch_seq(ctx, slot.id, owner_epoch)) {
                error = std::string("adaptive slot ") + label + " owner epoch is not adoptable";
                return false;
            }
        }
        return true;
    };
    if (!adopt_snapshot_owner(ctx_tgt, snapshot.owner_id_tgt, snapshot.owner_epoch_tgt, "target") ||
            (complete_mtp && !adopt_snapshot_owner(ctx_dft, snapshot.owner_id_dft, snapshot.owner_epoch_dft, "draft"))) {
        return false;
    }

    // Only now clear the live sequence. Any malformed file or incompatible
    // metadata has already returned, so a failed set operation leaves no
    // published prompt and no partial cache hit.
    if (!slot.prompt_clear()) {
        error = "adaptive slot memory cleanup failed";
        return false;
    }
    const bool target_ok = llama_state_seq_set_data_ext(ctx_tgt, snapshot.data_tgt.data(), snapshot.data_tgt.size(),
            slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) == snapshot.data_tgt.size() &&
        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) == snapshot.pos_tgt;
    bool draft_ok = true;
    if (complete_mtp) {
        draft_ok = llama_state_seq_set_data_ext(ctx_dft, snapshot.data_dft.data(), snapshot.data_dft.size(),
                slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) == snapshot.data_dft.size() &&
            llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot.id) == snapshot.pos_dft;
    }
    bool carry_ok = true;
    if (destination_mtp) {
        carry_ok = complete_mtp
            ? common_speculative_set_state(spec, slot.id, snapshot.data_spec, snapshot.pos_tgt)
            : common_speculative_set_state(spec, slot.id, {}, -1);
        if (carry_ok && complete_mtp) {
            carry_ok = common_speculative_is_ready(spec, slot.id, snapshot.pos_tgt + 1);
        }
    }
    if (!target_ok || !draft_ok || !carry_ok) {
        slot.prompt_clear();
        error = !target_ok ? "adaptive slot target restore failed" :
            !draft_ok ? "adaptive slot draft restore failed" : "adaptive MTP carry restore failed";
        return false;
    }

    const auto state_matches = [](llama_context * ctx, llama_seq_id seq_id,
            const std::vector<uint8_t> & expected, llama_state_seq_flags flags) {
        const size_t size = llama_state_seq_get_size_ext(ctx, seq_id, flags);
        if (size != expected.size()) {
            return false;
        }
        std::vector<uint8_t> actual(size);
        return llama_state_seq_get_data_ext(ctx, actual.data(), actual.size(), seq_id, flags) == size &&
            actual == expected;
    };
    const auto restore_full_state = [&]() {
        const bool target = llama_state_seq_set_data_ext(ctx_tgt, snapshot.data_tgt.data(), snapshot.data_tgt.size(),
                slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) == snapshot.data_tgt.size() &&
            llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) == snapshot.pos_tgt;
        const bool draft = !complete_mtp ||
            (llama_state_seq_set_data_ext(ctx_dft, snapshot.data_dft.data(), snapshot.data_dft.size(),
                    slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) == snapshot.data_dft.size() &&
                llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot.id) == snapshot.pos_dft);
        const bool carry = !destination_mtp ||
            (complete_mtp
                ? (common_speculative_set_state(spec, slot.id, snapshot.data_spec, snapshot.pos_tgt) &&
                   common_speculative_is_ready(spec, slot.id, snapshot.pos_tgt + 1))
                : common_speculative_set_state(spec, slot.id, {}, -1));
        return target && draft && carry;
    };

    bool dropped_checkpoint = false;
    llama_pos previous_pos_max = -1;
    int64_t previous_n_tokens = -1;
    for (const auto & source : snapshot.checkpoints) {
        if (source.n_tokens <= previous_n_tokens || source.pos_max <= previous_pos_max) {
            dropped_checkpoint = true;
            continue;
        }
        previous_n_tokens = source.n_tokens;
        previous_pos_max = source.pos_max;

        auto checkpoint = adaptive_slot_make_checkpoint(
            source, snapshot, ctx_tgt, ctx_dft, candidate.tokens, slot.id, dropped_checkpoint);
        if (!checkpoint) {
            continue;
        }

        adopt_checkpoint_owner(ctx_tgt, slot.id, slot.position_split_p > 0, true, *checkpoint, "slot snapshot target");
        const bool target_restored = checkpoint->restore_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const bool target_bounds = target_restored &&
            llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id) == checkpoint->pos_min &&
            llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) == checkpoint->pos_max;
        const bool target_state = target_bounds &&
            state_matches(ctx_tgt, slot.id, checkpoint->data_tgt, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        bool valid = target_state;
        bool draft_restored = true;
        bool draft_bounds = true;
        bool draft_state = true;
        if (valid && ctx_dft) {
            draft_restored = checkpoint->restore_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == common_checkpoint_restore::restored;
            const auto draft_pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_dft), slot.id);
            const auto draft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot.id);
            // MTP draft state may retain its base from position zero while the
            // target PARTIAL_ONLY state starts at the checkpoint window. The
            // end position must still align exactly; a swapped blob therefore
            // fails even when both checkpoints have the same byte size.
            draft_bounds = draft_restored && draft_pos_min >= 0 && draft_pos_min <= checkpoint->pos_min &&
                draft_pos_max == checkpoint->pos_max;
            draft_state = draft_bounds &&
                state_matches(ctx_dft, slot.id, checkpoint->data_dft, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            valid = draft_state;
            if (!draft_bounds) {
                SLT_WRN(slot, "adaptive checkpoint draft bounds actual=[%d,%d] expected_end=%d start_max=%d\n",
                        draft_pos_min, draft_pos_max, checkpoint->pos_max, checkpoint->pos_min);
            }
        }
        if (valid && spec && !checkpoint->data_spec.empty()) {
            valid = common_speculative_set_state(spec, slot.id, checkpoint->data_spec, checkpoint->pos_max) &&
                common_speculative_is_ready(spec, slot.id, checkpoint->pos_max + 1);
            if (valid) {
                std::vector<uint8_t> actual_spec;
                common_speculative_get_state(spec, slot.id, actual_spec);
                valid = actual_spec == checkpoint->data_spec;
            }
        }

        if (valid) {
            candidate.checkpoints.push_back(std::move(checkpoint));
        } else {
            SLT_WRN(slot, "discarding adaptive checkpoint n_tokens=%" PRId64 " pos=[%d,%d] target=(restore:%d bounds:%d state:%d) draft=(restore:%d bounds:%d state:%d)\n",
                    source.n_tokens, source.pos_min, source.pos_max, target_restored, target_bounds, target_state,
                    draft_restored, draft_bounds, draft_state);
            dropped_checkpoint = true;
        }
        if (!restore_full_state()) {
            slot.prompt_clear();
            error = "adaptive slot checkpoint validation disturbed the restored state";
            return false;
        }
    }
    if (dropped_checkpoint) {
        SLT_WRN(slot, "%s", "adaptive slot snapshot dropped incompatible checkpoints\n");
    }

    slot.prompt = std::move(candidate);
    // Only managed MTP supports the resident-weight bootstrap API; unmanaged
    // (embedded head) MTP must keep the legacy draft catch-up path instead.
    const bool mtp_managed =
        llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt)).managed;
    slot.bootstrap_pending = destination_mtp && !complete_mtp && mtp_managed;
    slot.just_restored = true;
    slot.restored_logits.clear();
    if (!snapshot.logits.empty() && snapshot.logits_n_tokens == (int32_t) slot.prompt.tokens.size()) {
        slot.restored_logits = snapshot.logits;
        slot.logits_last = snapshot.logits;
        slot.logits_last_n_tokens = snapshot.logits_n_tokens;
    }
    SLT_TRC(slot, "adaptive slot restore published tokens=%zu checkpoints=%zu complete_mtp=%d bootstrap=%d\n",
            slot.prompt.tokens.size(), slot.prompt.checkpoints.size(), complete_mtp, slot.bootstrap_pending);
    if (slot.bootstrap_pending) {
        SLT_INF(slot, "%s", "adaptive slot target restored; MTP bootstrap is required before a cache hit\n");
    }
    return true;
}

} // namespace

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        stop_auto_save_worker();
        gpu_power.shutdown();
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        server_metrics result = metrics;
        for (const server_slot & slot : slots) {
            // The completion hook only folds a generation into the metrics on
            // slot reset, so while a request was decoding the
            // predicted_tokens_seconds gauge stayed at 0 and telemetry
            // consumers (the Xbox UWP dashboard) could not show decode tok/s.
            // Fold the in-flight slot into this copy; the reset hook still
            // accounts it once in the cumulative metrics.
            if (slot.stats.n_gen > 0 && slot.stats.t_gen_us() > 0) {
                result.predict_bucket.add(slot.stats.n_gen, slot.stats.n_gen_steps(),
                                          (uint64_t) slot.stats.t_gen_us());
            }
            llama_kv_tail_coverage_aggregate tail_coverage;
            if (!llama_kv_tail_get_coverage_aggregate(ctx_tgt, slot.id, &tail_coverage)) {
                continue;
            }
            result.kv_tail_requested += tail_coverage.requested;
            result.kv_tail_exact += tail_coverage.exact;
            result.kv_tail_complete_groups += tail_coverage.complete_groups;
            result.kv_tail_partial_groups += tail_coverage.partial_groups;
            result.kv_tail_none_groups += tail_coverage.none_groups;
            result.kv_tail_degraded_sequences += tail_coverage.degradation_flags != 0;
        }
        if (prompt_cache) {
            result.prompt_cache_admission_attempts  = prompt_cache->admission_attempts;
            result.prompt_cache_admission_successes = prompt_cache->admission_successes;
            result.prompt_cache_admission_failures  = prompt_cache->admission_failures;
            result.prompt_cache_restore_attempts    = prompt_cache->restore_attempts;
            result.prompt_cache_restore_successes   = prompt_cache->restore_successes;
            result.prompt_cache_restore_failures    = prompt_cache->restore_failures;
            result.prompt_cache_accounted_bytes     = prompt_cache->accounted_size();
        }
        return result;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

    server_context_adaptive_status get_adaptive_status() const {
        std::lock_guard<std::mutex> lock(adaptive_status_mutex);
        return adaptive_status_snapshot;
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    server_gpu_power gpu_power;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;
    bool draft_owns_state = false;

    // Prepared before loading the resident model; used to reject stale explicit
    // snapshots without hashing a live model again during a transition.
    std::optional<server_model_identity> adaptive_model_identity;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots
    int32_t adaptive_long_ctx = 0;
    int32_t adaptive_draft_n_medium = 2;
    int32_t adaptive_draft_n_short  = 4;
    int32_t adaptive_draft_n_long   = 0;
    int32_t adaptive_batch_short    = 256;
    int32_t adaptive_ubatch_short   = 256;
    ggml_type adaptive_cache_type_k_short = GGML_TYPE_Q4_0;
    ggml_type adaptive_cache_type_v_short = GGML_TYPE_Q4_0;
    llama_kvarn_params adaptive_kvarn_short{};
    int32_t adaptive_cache_kvarn_bits_k_short = 0;
    int32_t adaptive_cache_kvarn_bits_v_short = 0;

    int32_t adaptive_batch_medium   = 256;
    int32_t adaptive_ubatch_medium  = 256;
    ggml_type adaptive_cache_type_k_medium = GGML_TYPE_Q4_0;
    ggml_type adaptive_cache_type_v_medium = GGML_TYPE_Q4_0;
    llama_kvarn_params adaptive_kvarn_medium{};
    int32_t adaptive_cache_kvarn_bits_k_medium = 0;
    int32_t adaptive_cache_kvarn_bits_v_medium = 0;

    int32_t adaptive_batch_long     = 256;
    int32_t adaptive_ubatch_long    = 256;
    ggml_type adaptive_cache_type_k_long = GGML_TYPE_Q4_0;
    ggml_type adaptive_cache_type_v_long = GGML_TYPE_Q4_0;
    llama_kvarn_params adaptive_kvarn_long{};
    int32_t adaptive_cache_kvarn_bits_k_long = 0;
    int32_t adaptive_cache_kvarn_bits_v_long = 0;
    int32_t adaptive_batch_xlong    = 0;
    int32_t adaptive_ubatch_xlong   = 0;
    int32_t adaptive_draft_n_xlong  = 0;
    ggml_type adaptive_cache_type_k_xlong = GGML_TYPE_Q4_0;
    ggml_type adaptive_cache_type_v_xlong = GGML_TYPE_Q4_0;
    llama_kvarn_params adaptive_kvarn_xlong{};
    int32_t adaptive_cache_kvarn_bits_k_xlong = 0;
    int32_t adaptive_cache_kvarn_bits_v_xlong = 0;

    int32_t adaptive_batch_xxlong   = 0;
    int32_t adaptive_ubatch_xxlong  = 0;
    int32_t adaptive_draft_n_xxlong = 0;
    ggml_type adaptive_cache_type_k_xxlong = GGML_TYPE_Q4_0;
    ggml_type adaptive_cache_type_v_xxlong = GGML_TYPE_Q4_0;
    llama_kvarn_params adaptive_kvarn_xxlong{};
    int32_t adaptive_cache_kvarn_bits_k_xxlong = 4;
    int32_t adaptive_cache_kvarn_bits_v_xxlong = 4;

    int32_t adaptive_batch_xxxlong   = 0;
    int32_t adaptive_ubatch_xxxlong  = 0;
    int32_t adaptive_draft_n_xxxlong = 0;
    ggml_type adaptive_cache_type_k_xxxlong = GGML_TYPE_Q4_0;
    ggml_type adaptive_cache_type_v_xxxlong = GGML_TYPE_Q4_0;
    llama_kvarn_params adaptive_kvarn_xxxlong{};
    int32_t adaptive_cache_kvarn_bits_k_xxxlong = 4;
    int32_t adaptive_cache_kvarn_bits_v_xxxlong = 4;

    float adaptive_p_min_base    = -1.0f;
    float adaptive_p_min_short   = -1.0f;
    float adaptive_p_min_medium  = -1.0f;
    float adaptive_p_min_long    = -1.0f;
    float adaptive_p_min_xlong   = -1.0f;
    float adaptive_p_min_xxlong  = -1.0f;
    float adaptive_p_min_xxxlong = -1.0f;

    // Per-tier KV cache for the resident MTP draft context. Each tier inherits
    // the global --spec-draft-type-k/-v unless overridden by
    // --spec-draft-type-k/-v-{s,m,l,xl,xxl,xxxl}.
    struct adaptive_spec_draft_kv {
        ggml_type type_k = GGML_TYPE_F16;
        ggml_type type_v = GGML_TYPE_F16;
        int32_t bits_k = 0;
        int32_t bits_v = 0;
        llama_kvarn_params kvarn{};
    };
    adaptive_spec_draft_kv adaptive_spec_draft_short;
    adaptive_spec_draft_kv adaptive_spec_draft_medium;
    adaptive_spec_draft_kv adaptive_spec_draft_long;
    adaptive_spec_draft_kv adaptive_spec_draft_xlong;
    adaptive_spec_draft_kv adaptive_spec_draft_xxlong;
    adaptive_spec_draft_kv adaptive_spec_draft_xxxlong;

    int32_t adaptive_max_ctx() const {
        if (params_base.ctx_size_xxxlong > 0) {
            return params_base.ctx_size_xxxlong;
        }
        if (params_base.ctx_size_xxlong > 0) {
            return params_base.ctx_size_xxlong;
        }
        if (params_base.ctx_size_xlong > 0) {
            return params_base.ctx_size_xlong;
        }
        return adaptive_long_ctx;
    }

    common_context_profile active_context_profile = COMMON_CONTEXT_PROFILE_LONG;
    bool adaptive_context_unavailable = false;
    bool adaptive_context_transitioning = false;

    enum adaptive_status_state : int {
        ADAPTIVE_STATUS_DISABLED = 0,
        ADAPTIVE_STATUS_READY,
        ADAPTIVE_STATUS_TRANSITIONING,
        ADAPTIVE_STATUS_UNAVAILABLE,
    };

    mutable std::mutex adaptive_status_mutex;
    server_context_adaptive_status adaptive_status_snapshot;
    bool elastic_paged_context = false;
    uint32_t paged_admission_blocks = 0;

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    // --- auto disk prompt/KV cache (opt-in: --slot-save-auto) ---
    // Default-constructed: empty and untouched when the feature is OFF (invariant 1).
    // `cur_fp` is the live model fingerprint, computed once at load (only when enabled).
    auto_cache_index auto_idx;
    model_fp         cur_fp;

    static constexpr size_t AUTO_SAVE_ASYNC_MAX_PENDING_JOBS = 2;
    static constexpr size_t AUTO_SAVE_ASYNC_MAX_INFLIGHT_BYTES = 1024ULL * 1024 * 1024;
    static constexpr size_t AUTO_SAVE_ASYNC_MAX_SINGLE_BYTES = 1536ULL * 1024 * 1024;

    struct auto_save_async_job {
        server_route_state_captured captured;
        std::vector<uint64_t> block_hashes;
        std::string reason;
        std::string store_dir;
        std::string current_model;
        std::string current_layout;
        int32_t max_count = 0;
        int64_t max_bytes = 0;
        uint64_t max_store_bytes = SIZE_MAX;
        uint32_t max_store_tokens = 0;
        uint32_t block = 256;
        uint64_t workspace = 0;
        size_t payload_bytes = 0;
        int id_slot = -1;
        int id_task = -1;
        double capture_ms = 0.0;
        bool split_prefix = false;
    };

    struct auto_save_async_state {
        std::mutex mtx;
        std::condition_variable cv;
        std::deque<auto_save_async_job> queue;
        std::unordered_set<std::string> inflight_paths;
        size_t queued_bytes = 0;
        size_t active_bytes = 0;
        bool stop = false;
        std::thread worker;
    };
    auto_save_async_state auto_save_async;

    // The ONE gate for the entire auto disk cache. When false, NO hook below does
    // any work (no scan, no hash, no alloc). This is invariant 1 - the first
    // statement of every auto_* hook is `if (!auto_cache_enabled()) return;`.
    bool auto_cache_enabled() const {
        return params_base.slot_save_auto && !params_base.slot_save_path.empty() &&
            params_base.lora_adapters.empty() && params_base.control_vectors.empty();
    }

    bool native_auto_restore_enabled() const {
        const char * value = std::getenv("LLAMA_NATIVE_SNAPSHOT_AUTO_RESTORE");
        return auto_cache_enabled() && value && std::strcmp(value, "1") == 0;
    }

    int64_t t_last_load_progress_ms = 0;
    std::string adaptive_remote_attn_host;
    uint16_t adaptive_remote_attn_port = 0;
    std::string adaptive_remote_attn_prefill = "remote";
    ggml_type adaptive_remote_attn_cache_type_k = GGML_TYPE_COUNT;
    ggml_type adaptive_remote_attn_cache_type_v = GGML_TYPE_COUNT;
    llama_remote_native_companion adaptive_remote_native_companion = LLAMA_REMOTE_COMPANION_NONE;
    // One-way PURE KVarN -> MIXED handoff: source descriptor captured before
    // the old context is destroyed (same resident model, no weight reload).
    server_mixed_kv_handoff::source_capture mixed_handoff_source_;
    std::unique_ptr<server_rkva_ahead> rkva_ahead_;
    std::shared_ptr<const common_prompt_checkpoint> rkva_ahead_checkpoint_;
    bool rkva_ahead_adopted_ = false;
    int rkva_ahead_attempt_task_ = -1;
    uint64_t rkva_ahead_owner_id_ = 0;
    uint64_t rkva_ahead_owner_epoch_ = 0;
    void mixed_handoff_capture() {
        mixed_handoff_source_ = server_mixed_kv_handoff::capture_source(ctx_tgt);
    }

    static bool rkva_ahead_same_kvarn(const llama_kvarn_params & a, const llama_kvarn_params & b) {
        return a.type == LLAMA_KVARN_K4V4_G128 && b.type == LLAMA_KVARN_K4V4_G128 &&
                a.key_bits == b.key_bits && a.value_bits == b.value_bits && a.group == b.group &&
                a.sinkhorn_iters == b.sinkhorn_iters && a.sink_tokens == b.sink_tokens;
    }

    bool rkva_ahead_has_cuda_headroom() const {
        auto * cuda = ggml_backend_dev_by_name("CUDA0");
        size_t free_bytes = 0, total_bytes = 0;
        if (cuda) ggml_backend_dev_memory(cuda, &free_bytes, &total_bytes);
        uint64_t layers = 0;
        for (uint32_t il = 0; il < model_tgt->hparams.n_layer(); ++il)
            if (model_tgt->hparams.has_kv(il) && !model_tgt->hparams.is_recr(il)) ++layers;
        const uint64_t capture_bytes = layers * llama_n_ubatch(ctx_tgt) * model_tgt->hparams.n_head_kv() *
                model_tgt->hparams.n_embd_head_k() * 2 * sizeof(float);
        if (cuda && free_bytes >= capture_bytes + (32ull << 20)) return true;
        SRV_WRN("RKVA ahead skipped: insufficient CUDA headroom (free=%zu, capture=%" PRIu64 ")\n",
                free_bytes, capture_bytes);
        return false;
    }

    void maybe_start_rkva_ahead() {
        if (rkva_ahead_) {
            if (slots.size() == 1 && slots.front().task &&
                    slots.front().task->id != rkva_ahead_attempt_task_) {
                auto & slot = slots.front();
                rkva_ahead_attempt_task_ = slot.task->id;
                if (slot.mctx || !slot.lora.empty() || !slot.task->params.lora.empty() ||
                        !params_base.lora_adapters.empty() || !params_base.control_vectors.empty() ||
                        slot.task->is_stateless() || !slot.task->params.cache_prompt ||
                        rkva_ahead_owner_id_ != llama_kvarn_state_owner_id(ctx_tgt) ||
                        rkva_ahead_owner_epoch_ != llama_kvarn_state_owner_epoch(ctx_tgt) ||
                        slot.task->tokens.has_media()) {
                    rkva_ahead_->invalidate();
                } else {
                    const auto & tokens = slot.task->tokens.get_tokens();
                    const int64_t boundary = server_prompt_checkpoint_boundary(tokens.size(),
                            std::min<int32_t>(4, llama_n_batch(ctx_tgt)), prompt_reuse_alignment());
                    const uint32_t old_target = rkva_ahead_->target();
                    const uint32_t target = uint32_t(std::max<int64_t>(old_target, boundary));
                    if (rkva_ahead_->extend(tokens, target) && target > old_target) {
                        SRV_INF("RKVA ahead: extending staged prefix from %u to %u tokens\n", old_target, target);
                    }
                }
            }
            return;
        }
        if (!ctx_tgt || !model_tgt || slots.size() != 1 || !prompt_cache ||
                params_base.n_ctx_checkpoints <= 0 || params_base.n_parallel != 1 || params_base.ctx_shift ||
                model_tgt->arch != LLM_ARCH_QWEN35 || ctx_dft ||
                adaptive_profile_is_mixed(active_context_profile) ||
                !adaptive_profile_is_mixed(COMMON_CONTEXT_PROFILE_XXXLONG) ||
                adaptive_draft_n_for_profile(COMMON_CONTEXT_PROFILE_XXXLONG) != 0 ||
                adaptive_remote_attn_host.empty() || params_base.kv_tail_tokens != "0" ||
                !params_base.lora_adapters.empty() || !params_base.control_vectors.empty()) return;
        const uint32_t origin = params_base.kv_position_split_p;
        const auto & local_kvarn = ctx_tgt->get_cparams().kvarn;
        const auto native_selection = adaptive_remote_native_companion;
        const bool native_companion = native_selection != LLAMA_REMOTE_COMPANION_NONE;
        const bool native_kvarn = native_selection == LLAMA_REMOTE_COMPANION_KVARN4;
        const bool matching_companion = native_kvarn ?
                adaptive_remote_attn_cache_type_k == GGML_TYPE_COUNT && adaptive_remote_attn_cache_type_v == GGML_TYPE_COUNT :
                !native_companion && adaptive_remote_attn_cache_type_k == GGML_TYPE_Q4_0 &&
                        adaptive_remote_attn_cache_type_v == GGML_TYPE_Q4_0;
        if (!origin || origin % 128 || params_base.n_ctx <= int32_t(origin) ||
                params_base.ctx_size_xxxlong <= int32_t(origin) ||
                !matching_companion ||
                !rkva_ahead_same_kvarn(local_kvarn, adaptive_kvarn_xxxlong)) return;
        const char * native_tail = std::getenv("GGML_RKVA_NATIVE_TAIL_TOKENS");
        if (native_tail && std::strcmp(native_tail, "128") != 0) return;
        auto & slot = slots.front();
        if (!slot.task || slot.id != 0 || slot.mctx || !slot.lora.empty() ||
                !slot.task->params.lora.empty() || slot.task->is_stateless() ||
                !slot.task->params.cache_prompt || slot.task->tokens.has_media() ||
                (slot.state != SLOT_STATE_PROCESSING_PROMPT && slot.state != SLOT_STATE_DONE_PROMPT) ||
                rkva_ahead_attempt_task_ == slot.task->id) return;
        const auto & all = slot.task->tokens.get_tokens();
        const int32_t alignment = prompt_reuse_alignment();
        if (alignment != 128) return;
        const int64_t target = server_prompt_checkpoint_boundary(all.size(),
                std::min<int32_t>(4, llama_n_batch(ctx_tgt)), alignment);
        if (target <= int64_t(origin) + 128 || target > params_base.n_ctx) return;
        ggml_remote_attn_geometry geo{};
        geo.n_head = model_tgt->hparams.n_head();
        geo.n_head_kv = model_tgt->hparams.n_head_kv();
        geo.head_dim = model_tgt->hparams.n_embd_head_k();
        if (geo.head_dim != 256 || !geo.n_head_kv) return;
        std::vector<int> layers;
        for (uint32_t il = 0; il < model_tgt->hparams.n_layer(); ++il)
            if (model_tgt->hparams.has_kv(il) && !model_tgt->hparams.is_recr(il)) layers.push_back(int(il));
        geo.n_layer_remote = uint32_t(layers.size());
        geo.max_ctx = uint32_t(params_base.ctx_size_xxxlong) - origin;
        geo.group_tokens = 128;
        geo.sinkhorn_iters = uint32_t(adaptive_kvarn_xxxlong.sinkhorn_iters);
        geo.kq_scale = model_tgt->hparams.f_attention_scale == 0.0f ?
                1.0f / std::sqrt(float(geo.head_dim)) : model_tgt->hparams.f_attention_scale;
        rkva_ahead_attempt_task_ = slot.task->id;
        if (!rkva_ahead_has_cuda_headroom()) return;
        const uint64_t owner_id = llama_kvarn_state_owner_id(ctx_tgt);
        const uint64_t owner_epoch = llama_kvarn_state_owner_epoch(ctx_tgt);
        if (!owner_id || !owner_epoch) return;
        try {
            auto ahead = std::make_unique<server_rkva_ahead>(adaptive_remote_attn_host.c_str(),
                    adaptive_remote_attn_port, geo, origin,
                    native_kvarn ? GGML_TYPE_F32 : adaptive_remote_attn_cache_type_k,
                    params_base.remote_attn_format.empty() ? nullptr : params_base.remote_attn_format.c_str(),
                    std::move(layers), std::vector<llama_token>(all.begin(), all.begin() + target),
                    params_base.remote_attn_wire_format.empty() ? nullptr : params_base.remote_attn_wire_format.c_str());
            if (!ahead->valid()) return;
            rkva_ahead_ = std::move(ahead);
            rkva_ahead_owner_id_ = owner_id;
            rkva_ahead_owner_epoch_ = owner_epoch;
            llama_kvarn_ahead_capture_set(ctx_tgt, origin, server_rkva_ahead::capture, rkva_ahead_.get());
            SRV_INF("RKVA ahead: staging [%u, %" PRId64 ") in background\n", origin, target);
        } catch (const std::exception & error) {
            SRV_WRN("RKVA ahead disabled: %s\n", error.what());
        }
    }

    int32_t adaptive_draft_n_for_profile(common_context_profile profile) const {
        switch (profile) {
            case COMMON_CONTEXT_PROFILE_MTP_SHORT: return adaptive_draft_n_short;
            case COMMON_CONTEXT_PROFILE_MTP:       return adaptive_draft_n_medium;
            case COMMON_CONTEXT_PROFILE_LONG:      return adaptive_draft_n_long;
            case COMMON_CONTEXT_PROFILE_XLONG:     return adaptive_draft_n_xlong;
            case COMMON_CONTEXT_PROFILE_XXLONG:    return adaptive_draft_n_xxlong;
            case COMMON_CONTEXT_PROFILE_XXXLONG:   return adaptive_draft_n_xxxlong;
            default:                               return 0;
        }
    }

    float adaptive_p_min_for_profile(common_context_profile profile) const {
        float p = -1.0f;
        switch (profile) {
            case COMMON_CONTEXT_PROFILE_MTP_SHORT: p = adaptive_p_min_short; break;
            case COMMON_CONTEXT_PROFILE_MTP:       p = adaptive_p_min_medium; break;
            case COMMON_CONTEXT_PROFILE_LONG:      p = adaptive_p_min_long; break;
            case COMMON_CONTEXT_PROFILE_XLONG:     p = adaptive_p_min_xlong; break;
            case COMMON_CONTEXT_PROFILE_XXLONG:    p = adaptive_p_min_xxlong; break;
            case COMMON_CONTEXT_PROFILE_XXXLONG:   p = adaptive_p_min_xxxlong; break;
            default: break;
        }
        return p >= 0.0f ? p : (adaptive_p_min_base >= 0.0f ? adaptive_p_min_base : params_base.speculative.draft.p_min);
    }

    // Managed NextN verifies contiguous token IDs. Image embeddings and
    // M-RoPE positions cannot be replayed as a token-only draft sequence.
    // Use the same context budget and KV layout, rebuilding the draft when
    // the next text request arrives, even within the same size profile.
    bool adaptive_media_mode = false;

    bool needs_media_mode(const server_task & task) const {
        return mctx && task.tokens.has_media() && adaptive_draft_n_for_profile(task.context_profile) > 0;
    }

    void apply_profile_params(common_context_profile profile) {
        const int32_t draft_n = adaptive_media_mode ? 0 : adaptive_draft_n_for_profile(profile);
        const int32_t draft_n_max = std::max({
            adaptive_draft_n_short, adaptive_draft_n_medium,
            adaptive_draft_n_long, adaptive_draft_n_xlong, adaptive_draft_n_xxlong,
            adaptive_draft_n_xxxlong
        });
        params_base.speculative.draft.n_max = draft_n;
        params_base.speculative.draft.p_min = adaptive_p_min_for_profile(profile);
        params_base.speculative.n_rs_seq_target = draft_n_max > 0 ? uint32_t(draft_n_max) : 0u;
        params_base.speculative.types = draft_n > 0
            ? std::vector<enum common_speculative_type>{ COMMON_SPECULATIVE_TYPE_DRAFT_MTP }
            : std::vector<enum common_speculative_type>{};
        if (profile == COMMON_CONTEXT_PROFILE_MTP_SHORT) {
            params_base.n_ctx = params_base.ctx_size_mtp_short;
            params_base.n_batch = adaptive_batch_short;
            params_base.n_ubatch = adaptive_ubatch_short;
            params_base.cache_type_k = adaptive_cache_type_k_short;
            params_base.cache_type_v = adaptive_cache_type_v_short;
            params_base.kvarn = adaptive_kvarn_short;
            params_base.cache_kvarn_bits_k = adaptive_cache_kvarn_bits_k_short;
            params_base.cache_kvarn_bits_v = adaptive_cache_kvarn_bits_v_short;
        } else if (profile == COMMON_CONTEXT_PROFILE_MTP) {
            params_base.n_ctx = params_base.ctx_size_mtp;
            params_base.n_batch = adaptive_batch_medium;
            params_base.n_ubatch = adaptive_ubatch_medium;
            params_base.cache_type_k = adaptive_cache_type_k_medium;
            params_base.cache_type_v = adaptive_cache_type_v_medium;
            params_base.kvarn = adaptive_kvarn_medium;
            params_base.cache_kvarn_bits_k = adaptive_cache_kvarn_bits_k_medium;
            params_base.cache_kvarn_bits_v = adaptive_cache_kvarn_bits_v_medium;
        } else if (profile == COMMON_CONTEXT_PROFILE_LONG) {
            params_base.n_ctx = adaptive_long_ctx;
            params_base.n_batch = adaptive_batch_long;
            params_base.n_ubatch = adaptive_ubatch_long;
            params_base.cache_type_k = adaptive_cache_type_k_long;
            params_base.cache_type_v = adaptive_cache_type_v_long;
            params_base.kvarn = adaptive_kvarn_long;
            params_base.cache_kvarn_bits_k = adaptive_cache_kvarn_bits_k_long;
            params_base.cache_kvarn_bits_v = adaptive_cache_kvarn_bits_v_long;
        } else if (profile == COMMON_CONTEXT_PROFILE_XLONG) {
            params_base.n_ctx = params_base.ctx_size_xlong;
            params_base.n_batch = adaptive_batch_xlong;
            params_base.n_ubatch = adaptive_ubatch_xlong;
            params_base.cache_type_k = adaptive_cache_type_k_xlong;
            params_base.cache_type_v = adaptive_cache_type_v_xlong;
            params_base.kvarn = adaptive_kvarn_xlong;
            params_base.cache_kvarn_bits_k = adaptive_cache_kvarn_bits_k_xlong;
            params_base.cache_kvarn_bits_v = adaptive_cache_kvarn_bits_v_xlong;
        } else if (profile == COMMON_CONTEXT_PROFILE_XXLONG) {
            params_base.n_ctx = params_base.ctx_size_xxlong;
            params_base.n_batch = adaptive_batch_xxlong;
            params_base.n_ubatch = adaptive_ubatch_xxlong;
            params_base.cache_type_k = adaptive_cache_type_k_xxlong;
            params_base.cache_type_v = adaptive_cache_type_v_xxlong;
            params_base.kvarn = adaptive_kvarn_xxlong;
            params_base.cache_kvarn_bits_k = adaptive_cache_kvarn_bits_k_xxlong;
            params_base.cache_kvarn_bits_v = adaptive_cache_kvarn_bits_v_xxlong;
        } else if (profile == COMMON_CONTEXT_PROFILE_XXXLONG) {
            params_base.n_ctx = params_base.ctx_size_xxxlong;
            params_base.n_batch = adaptive_batch_xxxlong;
            params_base.n_ubatch = adaptive_ubatch_xxxlong;
            params_base.cache_type_k = adaptive_cache_type_k_xxxlong;
            params_base.cache_type_v = adaptive_cache_type_v_xxxlong;
            params_base.kvarn = adaptive_kvarn_xxxlong;
            params_base.cache_kvarn_bits_k = adaptive_cache_kvarn_bits_k_xxxlong;
            params_base.cache_kvarn_bits_v = adaptive_cache_kvarn_bits_v_xxxlong;
        }
        if (params_base.remote_attn_min_ctx_size > 0) {
            const bool enable_remote_attn = common_context_remote_attn_enabled(params_base, params_base.n_ctx);
            params_base.remote_attn_host = enable_remote_attn ? adaptive_remote_attn_host : "";
            params_base.remote_attn_port = enable_remote_attn ? adaptive_remote_attn_port : 0;
            params_base.remote_attn_prefill = enable_remote_attn ? adaptive_remote_attn_prefill : "remote";
            params_base.remote_attn_cache_type_k = enable_remote_attn ? adaptive_remote_attn_cache_type_k : GGML_TYPE_COUNT;
            params_base.remote_attn_cache_type_v = enable_remote_attn ? adaptive_remote_attn_cache_type_v : GGML_TYPE_COUNT;
            SRV_INF("adaptive remote attention: profile=%s, ctx=%d, threshold=%d, backend=%s, prefill=%s\n",
                    adaptive_status_profile_name((int) profile).c_str(), params_base.n_ctx,
                    params_base.remote_attn_min_ctx_size,
                    enable_remote_attn ? params_base.remote_attn_host.c_str() : "off",
                    params_base.remote_attn_prefill.c_str());
        }
        const adaptive_spec_draft_kv * draft_kv = nullptr;
        switch (profile) {
            case COMMON_CONTEXT_PROFILE_MTP_SHORT: draft_kv = &adaptive_spec_draft_short; break;
            case COMMON_CONTEXT_PROFILE_MTP:       draft_kv = &adaptive_spec_draft_medium; break;
            case COMMON_CONTEXT_PROFILE_LONG:      draft_kv = &adaptive_spec_draft_long; break;
            case COMMON_CONTEXT_PROFILE_XLONG:     draft_kv = &adaptive_spec_draft_xlong; break;
            case COMMON_CONTEXT_PROFILE_XXLONG:    draft_kv = &adaptive_spec_draft_xxlong; break;
            case COMMON_CONTEXT_PROFILE_XXXLONG:   draft_kv = &adaptive_spec_draft_xxxlong; break;
            default: break;
        }
        if (draft_kv != nullptr) {
            params_base.speculative.draft.cache_type_k = draft_kv->type_k;
            params_base.speculative.draft.cache_type_v = draft_kv->type_v;
            params_base.speculative.draft.cache_kvarn_bits_k = draft_kv->bits_k;
            params_base.speculative.draft.cache_kvarn_bits_v = draft_kv->bits_v;
            params_base.speculative.draft.kvarn = draft_kv->kvarn;
        }
        params_base.n_parallel = 1;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;
    }

    static std::string adaptive_status_profile_name(int profile) {
        switch (profile) {
            case COMMON_CONTEXT_PROFILE_MTP_SHORT: return "mtp-short";
            case COMMON_CONTEXT_PROFILE_MTP:       return "mtp";
            case COMMON_CONTEXT_PROFILE_LONG:      return "long";
            case COMMON_CONTEXT_PROFILE_XLONG:     return "xlong";
            case COMMON_CONTEXT_PROFILE_XXLONG:    return "xxlong";
            case COMMON_CONTEXT_PROFILE_XXXLONG:   return "xxxlong";
            default:                               return "unknown";
        }
    }

    static std::string adaptive_status_state_name(int state) {
        switch (state) {
            case ADAPTIVE_STATUS_READY:         return "ready";
            case ADAPTIVE_STATUS_TRANSITIONING: return "transitioning";
            case ADAPTIVE_STATUS_UNAVAILABLE:   return "unavailable";
            default:                            return "disabled";
        }
    }

    void publish_adaptive_status() {
        const bool enabled = common_context_is_adaptive(params_base);
        server_context_adaptive_status snapshot;
        snapshot.enabled = enabled;
        snapshot.profile = !enabled ? "disabled" : adaptive_context_unavailable ? "none" : adaptive_status_profile_name(static_cast<int>(active_context_profile));
        snapshot.context_size_long = enabled ? n_ctx_slot() : 0;
        snapshot.context_size = enabled && !adaptive_context_unavailable && ctx_tgt ? active_n_ctx_slot() : 0;
        snapshot.mtp_weights_resident = enabled && model_tgt && llama_model_mtp_weights_get_info(model_tgt).resident;
        const int state = !enabled ? ADAPTIVE_STATUS_DISABLED
            : adaptive_context_unavailable ? ADAPTIVE_STATUS_UNAVAILABLE
            : adaptive_context_transitioning ? ADAPTIVE_STATUS_TRANSITIONING
            : ADAPTIVE_STATUS_READY;
        snapshot.state = adaptive_status_state_name(state);
        std::lock_guard<std::mutex> lock(adaptive_status_mutex);
        adaptive_status_snapshot = std::move(snapshot);
    }

    void destroy() {
        stop_auto_save_worker();
        prompt_cache.reset();
        spec.reset();
        spec_init.reset();

        ctx_dft          = nullptr;
        model_dft        = nullptr;
        draft_owns_state = false;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    // ----- auto disk cache: fingerprint, index, restore, save (all gated by auto_cache_enabled()) -----

    // hash of the active LoRA set (ids/scales) for the fingerprint; 0 when no adapter is active.
    static uint64_t auto_lora_hash(const std::vector<common_adapter_lora_info> & lora) {
        uint64_t h = 0xcbf29ce484222325ULL;
        bool any = false;
        for (const auto & a : lora) {
            if (a.scale == 0.0f) {
                continue; // disabled adapter does not affect inference identity
            }
            any = true;
            for (char c : a.path) {
                h ^= (uint64_t) (unsigned char) c; h *= 0x100000001b3ULL;
            }
            uint32_t sc; std::memcpy(&sc, &a.scale, sizeof(sc));
            h = auto_hash_mix(h, (int32_t) sc);
        }
        return any ? h : 0;
    }

    // Stable model hash used by the unified token-prefix index. Context capacity
    // and block size are intentionally not part of it.
    uint64_t auto_model_hash_base() const {
        char desc[256] = {0};
        llama_model_desc(model_tgt, desc, sizeof(desc));
        uint64_t h = 0xcbf29ce484222325ULL;
        for (const char * p = desc; *p; ++p) {
            h ^= (uint64_t) (unsigned char) *p; h *= 0x100000001b3ULL;
        }
        const uint64_t sz = llama_model_size(model_tgt);
        const uint64_t np = llama_model_n_params(model_tgt);
        h = auto_hash_mix(h, (int32_t) (sz & 0xFFFFFFFFu)); h = auto_hash_mix(h, (int32_t) (sz >> 32));
        h = auto_hash_mix(h, (int32_t) (np & 0xFFFFFFFFu)); h = auto_hash_mix(h, (int32_t) (np >> 32));

        GGML_ASSERT(adaptive_model_identity);
        // Mix only the model identity: the KV representation is deliberately NOT
        // part of the salt, so a q4_0 branch point stays discoverable from a
        // KVarN context (and the reverse). The restore path converts convertible
        // layouts and rejects the rest by layout.
        const std::string identity = adaptive_model_identity->fingerprint();
        for (unsigned char c : identity) {
            h = auto_hash_mix(h, c);
        }
        return h;
    }

    // Legacy .meta files used the context and block as part of fp_model. This
    // exact formula is retained only to authenticate an upgrade into the
    // unified envelope; no new file uses it as its identity.
    uint64_t auto_legacy_model_hash(uint32_t n_ctx_value, uint32_t block) const {
        uint64_t h = auto_model_hash_base();
        h = auto_hash_mix(h, (int32_t) n_ctx_value);
        h = auto_hash_mix(h, (int32_t) block);
        return h;
    }

    bool auto_legacy_fp_compatible(const model_fp & legacy) const {
        if (!legacy.fp_n_ctx || !legacy.fp_block ||
                legacy.fp_model != auto_legacy_model_hash(legacy.fp_n_ctx, legacy.fp_block)) {
            return false;
        }
        // Context capacity and index block are deliberately allowed to differ;
        // all representation/position-affecting fields remain exact matches.
        model_fp expected = cur_fp;
        expected.fp_model = legacy.fp_model;
        expected.fp_n_ctx = legacy.fp_n_ctx;
        expected.fp_block = legacy.fp_block;
        return expected == legacy;
    }

    // Compute the live model fingerprint once at load (invariant 3). Pure-CPU; only called from
    // an auto_cache_enabled() branch so it costs nothing when OFF.
    // See README "Automatic disk prompt cache" for which flags invalidate the cache.
    model_fp auto_compute_fingerprint() const {
        model_fp fp;
        // The shared-store salt deliberately excludes the active context
        // capacity and configured block size: a snapshot made by a 32k/256
        // child must be discoverable by a 97k child, and a 64-sized child may
        // still consume the same target state when it fits.
        fp.fp_model       = auto_model_hash_base();
        fp.fp_n_vocab     = (uint32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
        fp.fp_n_ctx_train = (uint32_t) llama_model_n_ctx_train(model_tgt);
        fp.fp_n_embd      = (uint32_t) llama_model_n_embd(model_tgt);
        fp.fp_n_layer     = (uint32_t) llama_model_n_layer(model_tgt);
        fp.fp_rope_type   = (uint32_t) llama_model_rope_type(model_tgt);
        // K/V cache type has no live-ctx getter - capture from the server's own params (the value
        // used to construct ctx_tgt). Blob-layout-critical: a Q4_0-KV blob into an F16 ctx corrupts.
        fp.fp_cache_k     = (uint32_t) params_base.cache_type_k;
        fp.fp_cache_v     = (uint32_t) params_base.cache_type_v;
        fp.fp_n_ctx       = (uint32_t) llama_n_ctx_seq(ctx_tgt);
        fp.fp_kv_full     = (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) ? 1u : 0u;
        fp.fp_block       = (uint32_t) params_base.slot_save_block;
        // effective rope scale (positions are baked into the saved state). rope_freq_scale==0 means
        // "use the model's trained value", so fall back to that for a stable comparison.
        float rs = params_base.rope_freq_scale != 0.0f
                       ? params_base.rope_freq_scale
                       : llama_model_rope_freq_scale_train(model_tgt);
        uint32_t rsb; std::memcpy(&rsb, &rs, sizeof(rsb));
        fp.fp_rope_scale  = (uint64_t) rsb;
        // rope_freq_base + the five YaRN params also bake positions into the saved
        // KV, so they MUST be part of identity. There is no public getter for the model's trained
        // rope base, so we normalize "use-model-default" to a single canonical 0 sentinel: when the
        // operator left the knob at its default (rope_freq_base==0; YaRN floats<0, i.e. -1.0 "auto";
        // yarn_orig_ctx<=0), we store 0. Two runs that both rely on the model default thus match;
        // any explicit override (or two different overrides) yields a different fp and refuses
        // (conservative - a needless miss is safe, a wrong restore is not). yarn_orig_ctx is an int.
        auto bitcast_f = [](float v) -> uint32_t { uint32_t u; std::memcpy(&u, &v, sizeof(u)); return u; };
        auto norm_yarn = [&](float v) -> uint32_t { return v < 0.0f ? 0u : bitcast_f(v); }; // <0 == model default
        const float rb = params_base.rope_freq_base > 0.0f ? params_base.rope_freq_base : 0.0f; // 0 == model default
        uint32_t rbb; std::memcpy(&rbb, &rb, sizeof(rbb));
        fp.fp_rope_base      = (uint64_t) rbb;
        fp.fp_yarn_ext       = norm_yarn(params_base.yarn_ext_factor);
        fp.fp_yarn_attn      = norm_yarn(params_base.yarn_attn_factor);
        fp.fp_yarn_beta_fast = norm_yarn(params_base.yarn_beta_fast);
        fp.fp_yarn_beta_slow = norm_yarn(params_base.yarn_beta_slow);
        fp.fp_yarn_orig_ctx  = params_base.yarn_orig_ctx > 0 ? (uint32_t) params_base.yarn_orig_ctx : 0u;
        // LoRA: fingerprint the global adapter set so a snapshot under adapter A never restores
        // under B. (Per-request adapter overrides additionally gate at the restore hook.)
        fp.fp_lora        = auto_lora_hash(params_base.lora_adapters);
        // deployment-shape bit (invariant 3): text-only server vs --mmproj server get
        // disjoint stores (mmproj-aware rope/projector wiring can change the text KV layout).
        fp.fp_mmproj_loaded = (mctx != nullptr) ? 1u : 0u;
        return fp;
    }

    // Auto-snapshot filename: model-fp prefix lets the startup scan reject foreign-model files by
    // name before opening anything; chain-hash + token-count make it deterministic across processes
    // (a same-prefix save from another process yields the same name -> atomic-rename-idempotent).
    std::string auto_state_filename(uint64_t chain_hash, size_t n_tokens) const {
        char buf[96]; // "auto-" + 16 hex fp + "-" + 16 hex hash + "-" + up to 20-digit count + ".bin" < 96
        snprintf(buf, sizeof(buf), "auto-%016" PRIx64 "-%016" PRIx64 "-%zu.bin",
                 cur_fp.fp_model, chain_hash, n_tokens);
        return (std::filesystem::path(params_base.slot_save_path) / buf).string();
    }

    static bool route_snapshot_is_generic(const server_route_state_file & file) {
        if (file.has_native_remote_marker) {
            return server_native_slot::generic_route_eligible(true, file.native_remote, false);
        }
        try {
            const common_json layout = common_json::parse(file.layout);
            // Old mixed-layout envelopes have no recorded origin P and may
            // contain a native owner. Generic route readers reject RKVK.
            return layout.is_object() && server_native_slot::generic_route_eligible(
                    false, false, layout.value("mixed_kv", false));
        } catch (const std::exception &) {
            return false;
        }
    }

    std::optional<server_route_state_file> auto_find_exact_snapshot(const llama_tokens & tokens) {
        if (!auto_cache_enabled() || !adaptive_model_identity || tokens.empty()) {
            return std::nullopt;
        }
        const uint32_t block = auto_index_block(params_base.slot_save_block);
        const auto bhs = auto_block_hashes(tokens, (int) block, cur_fp.fp_model);
        if (bhs.empty()) {
            return std::nullopt;
        }
        uint64_t full_hash = bhs.back();
        for (size_t i = tokens.size() - tokens.size() % block; i < tokens.size(); ++i) {
            full_hash = auto_hash_mix(full_hash, tokens[i]);
        }
        const std::string expected_path = auto_state_filename(full_hash, tokens.size());
        if (auto file = read_unified_snapshot(expected_path, false); file && route_snapshot_is_generic(*file) &&
                file->model == adaptive_model_identity->fingerprint() &&
                common_prompt_cache_layout_reusable(file->layout, common_prompt_cache_layout(ctx_tgt)) &&
                file->tokens == tokens) {
            return file;
        }

        // A snapshot written by another compatible child may use a different
        // filename/block namespace. Reuse it by identity/content, still via
        // the same canonical reader and without writing a route copy.
        std::vector<std::string> indexed;
        {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            indexed.assign(auto_idx.indexed_files.begin(), auto_idx.indexed_files.end());
        }
        for (const auto & path : indexed) {
            if (auto file = read_unified_snapshot(path, false); file && route_snapshot_is_generic(*file) &&
                    file->model == adaptive_model_identity->fingerprint() &&
                    common_prompt_cache_layout_reusable(file->layout, common_prompt_cache_layout(ctx_tgt)) &&
                    file->tokens == tokens) {
                return file;
            }
        }
        return std::nullopt;
    }

    // Deterministic automatic-store path for an exact token prefix in this
    // child's own layout namespace.
    std::string auto_state_path_for(const llama_tokens & tokens) const {
        if (tokens.empty()) {
            return {};
        }
        const uint32_t block = auto_index_block(params_base.slot_save_block);
        const auto bhs = auto_block_hashes(tokens, (int) block, cur_fp.fp_model);
        if (bhs.empty()) {
            return {};
        }
        uint64_t full_hash = bhs.back();
        for (size_t i = tokens.size() - tokens.size() % block; i < tokens.size(); ++i) {
            full_hash = auto_hash_mix(full_hash, tokens[i]);
        }
        return auto_state_filename(full_hash, tokens.size());
    }

    // Explicit q4_0/q4_0 -> native compact snapshot conversion for the route
    // restore path. The converted snapshot is published in the automatic store
    // under its deterministic name with recorded provenance, so later restores
    // reuse it without converting again. Returns the converted path, empty on
    // any failure. This is lossy and is never reported as a native prefill.
    std::string convert_route_snapshot(const server_route_state_file & source_file,
            server_route_state_lease * source_lease) {
        if (!ctx_tgt || !adaptive_model_identity || source_file.tokens.empty()) {
            return {};
        }
        const std::string target_layout = common_prompt_cache_layout(ctx_tgt);
        std::string source_type_k;
        std::string source_type_v;
        if (!common_prompt_cache_layout_convertible(source_file.layout, target_layout,
                &source_type_k, &source_type_v)) {
            SRV_WRN("route conversion rejected: source layout is not convertible to this child's layout\n  source=%s\n  target=%s\n",
                    source_file.layout.c_str(), target_layout.c_str());
            return {};
        }
        bool destination_kvarn = false;
        try {
            const common_json layout = common_json::parse(target_layout);
            destination_kvarn = layout.value("kv_layout_known", true) == false;
        } catch (...) {
            destination_kvarn = false;
        }
        if (!destination_kvarn) {
            SRV_WRN("%s", "route conversion rejected: destination is not a KVarN cache\n");
            return {};
        }
        // The source format is validated by the converter itself; only the
        // restricted q4_0/q4_0 shape parses."
        if (!auto_cache_enabled()) {
            SRV_WRN("%s", "route conversion requires the automatic snapshot store (slot-save-auto + slot-save-path)\n");
            return {};
        }
        const std::string converted_path = auto_state_path_for(source_file.tokens);
        if (converted_path.empty()) {
            return {};
        }

        // Reuse a previously converted snapshot whenever it matches exactly.
        if (auto existing = read_unified_snapshot(converted_path, true); existing &&
                existing->model == adaptive_model_identity->fingerprint() &&
                existing->layout == target_layout && existing->tokens == source_file.tokens) {
            SRV_INF("converted route snapshot reused: path=%s tokens=%zu\n",
                    converted_path.c_str(), source_file.tokens.size());
            return converted_path;
        }

        static std::atomic<uint64_t> conversion_nonce{0};
        const std::string native_tmp = converted_path + ".tmp-convert-native-" +
            std::to_string(ggml_time_us()) + "-" +
            std::to_string(conversion_nonce.fetch_add(1, std::memory_order_relaxed));
        llama_tokens tokens(source_file.tokens.size());
        size_t count = 0;
        const int64_t conversion_started = ggml_time_us();
        const auto source_layout = common_json::parse(source_file.layout);
        if (!source_layout.contains("rotation_k") || !source_layout.contains("rotation_v")) {
            SRV_WRN("%s", "route conversion rejected: source rotation metadata missing\n");
            return {};
        }
        const size_t converted = llama_state_seq_convert_file_rotated(ctx_tgt,
                source_file.state_path.c_str(), 0, source_file.state_bytes, source_file.state_checksum,
                native_tmp.c_str(), tokens.data(), tokens.size(), &count,
                source_layout.at("rotation_k").get<int32_t>(),
                source_layout.at("rotation_v").get<int32_t>());
        if (!converted || count != source_file.tokens.size() || tokens != source_file.tokens) {
            std::error_code ec;
            std::filesystem::remove(native_tmp, ec);
            SRV_WRN("route conversion failed for %s elapsed_ms=%.3f backend=cpu source=disk\n",
                    source_file.state_path.c_str(), (ggml_time_us() - conversion_started) / 1000.0);
            return {};
        }
        const double conversion_ms = (ggml_time_us() - conversion_started) / 1000.0;
        const std::string target_format = string_format("kvarn_k%dv%d_g128",
                params_base.cache_kvarn_bits_k, params_base.cache_kvarn_bits_v);
        const std::string provenance = common_json{
            {"converter", 1},
            {"source_path", std::filesystem::path(source_file.state_path).filename().string()},
            {"source_checksum", source_file.state_checksum},
            {"source_format", "q4_0/q4_0"},
            {"target_format", target_format},
        }.dump();
        // Publication takes the exclusive store lock, so the shared source
        // reference (which also shares that lock) must be dropped first. The
        // converted native file is already complete and self-contained.
        if (source_lease != nullptr) {
            source_lease->release();
        }
        if (!server_route_state_adopt_native(native_tmp, converted_path,
                adaptive_model_identity->fingerprint(), target_layout, source_file.tokens,
                auto_store_max_tokens(), auto_index_block(params_base.slot_save_block),
                auto_store_max_bytes(), &provenance)) {
            std::error_code ec;
            std::filesystem::remove(native_tmp, ec);
            SRV_WRN("route conversion publication failed for %s\n", converted_path.c_str());
            return {};
        }
        std::error_code ec;
        std::filesystem::remove(native_tmp, ec);
        SRV_INF("route snapshot converted: %s -> %s tokens=%zu bytes=%zu target=%s "
                "conversion_ms=%.3f backend=cpu source=disk layout=%s\n",
                source_file.state_path.c_str(), converted_path.c_str(), source_file.tokens.size(),
                converted, target_format.c_str(), conversion_ms, target_layout.c_str());
        return converted_path;
    }

    uint64_t auto_store_max_bytes() const {
        return params_base.slot_save_max_bytes > 0
            ? uint64_t(params_base.slot_save_max_bytes) : SIZE_MAX;
    }

    uint32_t auto_store_max_tokens() const {
        uint64_t result = std::max<int32_t>(llama_n_ctx_seq(ctx_tgt), adaptive_max_ctx());
        result = std::max<uint64_t>(result, params_base.ctx_size_mtp);
        result = std::max<uint64_t>(result, params_base.ctx_size_mtp_short);
        result = std::max<uint64_t>(result, params_base.ctx_size_xlong);
        result = std::max<uint64_t>(result, params_base.ctx_size_xxlong);
        result = std::max<uint64_t>(result, params_base.ctx_size_xxxlong);
        return result > UINT32_MAX ? UINT32_MAX : (uint32_t) result;
    }

    std::optional<server_route_state_file> read_unified_snapshot(const std::string & path,
            bool verify_payload = true, server_route_state_store_lock * exclusive_store_lock = nullptr) const {
        try {
            return server_route_state_read(path, auto_store_max_bytes(), auto_store_max_tokens(),
                                           verify_payload, exclusive_store_lock);
        } catch (const std::exception & error) {
            SRV_WRN("unified snapshot ignored at %s: %s\n", path.c_str(), error.what());
            return std::nullopt;
        }
    }

    // Keep each snapshot: a longer state cannot replace a shorter branch point.
    void auto_index_insert_locked(uint32_t block, uint64_t boundary, const auto_cache_entry & e) {
        auto_idx.by_boundary.emplace(auto_boundary_key(block, boundary), e);
        auto_idx.index_blocks.insert(auto_index_block(block));
    }

    // A q4_0/q4_0 snapshot is convertible to a KVarN destination by the restricted
    // converter, and the restore path persists the conversion before loading it.
    // Such snapshots stay indexable and selectable instead of being a hard miss.
    bool auto_convertible_q4_layout(const std::string & layout) const {
        // The KVarN destination is an unknown-memory-layout profile
        // (kv_layout_known=false); the q4 family is a known one. The restricted
        // converter validates the exact q4_0 source shape itself.
        bool destination_kvarn = false;
        try {
            const common_json target = common_json::parse(common_prompt_cache_layout(ctx_tgt));
            destination_kvarn = target.value("kv_layout_known", true) == false;
        } catch (...) {
            destination_kvarn = false;
        }
        if (!destination_kvarn) {
            return false;
        }
        try {
            const common_json parsed = common_json::parse(layout);
            return parsed.value("kv_layout_known", false) == true;
        } catch (...) {
            return false;
        }
    }

    // Native pure/split KVarN imports are semantically indexable in both
    // directions. The transactional reader enforces P/capacity and rejects
    // occupied overflow before any destination mutation.
    bool auto_importable_kvarn_layout(const std::string & layout) const {
        const auto target_layout = common_prompt_cache_layout(ctx_tgt);
        return common_prompt_cache_layout_pure_to_split(layout, target_layout) ||
            common_prompt_cache_layout_split_to_pure(layout, target_layout);
    }

    // Read canonical snapshot metadata and skip incompatible files. Caller holds auto_idx.mtx.
    // Both route handoff files and auto-cache files are intentionally discovered here.
    void auto_index_scan_locked() {
        std::error_code mec;
        const auto dmt = std::filesystem::last_write_time(params_base.slot_save_path, mec);
        if (!mec) {
            auto_idx.dir_mtime = dmt; // snapshot the dir mtime we are scanning at
        }
        const std::string current_model = adaptive_model_identity->fingerprint();
        const std::string current_layout = common_prompt_cache_layout(ctx_tgt);
        std::error_code ec;
        for (std::filesystem::directory_iterator it(params_base.slot_save_path, ec), end;
             !ec && it != end; it.increment(ec)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) {
                continue;
            }
            const std::string p = it->path().string();
            const std::string base = it->path().filename().string();
            if (p.size() < 4 || p.compare(p.size() - 4, 4, ".bin") != 0 ||
                    base.find(".tmp") != std::string::npos || auto_idx.indexed_files.count(p)) {
                continue;
            }
            auto file = read_unified_snapshot(p, false);
            if (!file) {
                // Upgrade the compatible phase-1 auto-cache file in place. The
                // old .meta is read only to authenticate identity/tokens; the
                // native payload is copied in 8 MiB chunks and atomically
                // replaced with the common footer before it can be indexed.
                model_fp legacy_fp;
                llama_tokens legacy_tokens;
                if (slot_meta_read(p, legacy_fp, legacy_tokens, auto_store_max_tokens()) &&
                        auto_legacy_fp_compatible(legacy_fp) &&
                        server_route_state_adopt_legacy(p, current_model, current_layout,
                            legacy_tokens, legacy_fp.fp_n_ctx, legacy_fp.fp_block, auto_store_max_bytes())) {
                    std::error_code legacy_ec;
                    std::filesystem::remove(slot_meta_sidecar_path(p), legacy_ec);
                        file = read_unified_snapshot(p);
                    if (file) {
                        SRV_INF("unified snapshot adopted legacy auto-cache file: %s\n", p.c_str());
                    }
                }
            }
            if (!file) {
                continue; // incompatible/corrupt or incomplete publication
            }
            auto_idx.indexed_files.insert(p);
            if (file->has_native_remote_marker && file->native_remote && !native_auto_restore_enabled()) {
                continue;
            }
            if (file->model != current_model) {
                SRV_WRN("unified snapshot ignored at %s: model identity mismatch\n", p.c_str());
                continue; // identity mismatch is a safe miss, not a fallback restore
            }
            if (!common_prompt_cache_layout_reusable(file->layout, current_layout) &&
                    !auto_convertible_q4_layout(file->layout) &&
                    !auto_importable_kvarn_layout(file->layout)) {
                SRV_WRN("unified snapshot ignored at %s: KV/attention/RoPE layout mismatch\n  source=%s\n  target=%s\n",
                        p.c_str(), file->layout.c_str(), current_layout.c_str());
                continue; // layout mismatch is a safe miss, not a fallback restore
            }
            if (file->tokens.empty()) {
                SRV_WRN("unified snapshot ignored at %s: empty token prefix\n", p.c_str());
                continue;
            }
            const uint32_t block = auto_index_block(file->index_block);
            const auto bhs = auto_block_hashes(file->tokens, (int) block, cur_fp.fp_model);
            auto_cache_entry e{ p, (uint32_t) file->tokens.size(), block, file->model, file->layout };
            for (uint64_t bh : bhs) {
                auto_index_insert_locked(block, bh, e);
            }
        }
        if (ec) {
            SRV_WRN("unified snapshot index scan failed at %s: %s\n",
                    params_base.slot_save_path.c_str(), ec.message().c_str());
        }
    }

    // One-time startup scan: builds the initial index. Invariant 1: only ever called from an
    // auto_cache_enabled() branch.
    void auto_index_scan() {
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        auto_idx.by_boundary.clear();
        auto_idx.indexed_files.clear();
        auto_idx.index_blocks.clear();
        auto_idx.last_refresh = std::chrono::steady_clock::now();
        auto_index_scan_locked();
    }

    // Cross-process refresh: make snapshots that OTHER processes created visible here WITHOUT a
    // restart. Cheap by design: throttled to at most once per AUTO_REFRESH_MIN_MS, and even then it
    // only does one stat of the dir mtime - a full re-scan happens ONLY when the dir actually changed
    // (a peer create/rename/delete bumps the dir mtime) or when `force` is set (a lookup miss, where
    // we are about to pay a cold prefill anyway so the scan is free in comparison). On a change we
    // also drop entries whose files a peer evicted. CALLER MUST HOLD auto_idx.mtx.
    void auto_index_refresh_locked(bool force) {
        const auto now = std::chrono::steady_clock::now();
        if (!force &&
            now - auto_idx.last_refresh < std::chrono::milliseconds(AUTO_REFRESH_MIN_MS)) {
            return; // throttled: avoid a stat storm during a burst of lookups
        }
        auto_idx.last_refresh = now;
        std::error_code ec;
        const auto dmt = std::filesystem::last_write_time(params_base.slot_save_path, ec);
        if (!ec && dmt == auto_idx.dir_mtime && !force) {
            return; // nothing changed on disk since the last scan
        }
        // a peer changed the dir (or forced): re-scan for NEW files, then reconcile deletions.
        auto_index_scan_locked();
        auto_index_drop_missing_locked();
    }

    // Longest-prefix lookup over the request tokens. The shared index may contain
    // snapshots written with different block sizes, so search every discovered
    // block namespace and then select the deepest verified prefix.
    std::optional<auto_cache_entry> auto_index_lookup(const llama_tokens & req, bool allow_native = false,
            const std::string * excluded_path = nullptr) {
        if (!auto_cache_enabled()) {
            return std::nullopt; // off by default
        }
        // The ordinary manifest layout omits P/C. Filter only names created by
        // the split-prefix publisher in native split destinations; the state
        // reader still authenticates the frame before committing the restore.
        const bool native_split = llama_remote_native_kvarn_enabled(ctx_tgt);
        const uint32_t split_p = native_split ? server_effective_position_split_p(params_base) : 0;
        const uint32_t split_c = native_split ? llama_n_ctx_seq(ctx_tgt) : 0;
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        // Cross-process visibility: cheaply pick up snapshots a peer process created since our last
        // scan (throttled dir-mtime check). Then search; on a MISS, force a re-scan and search again
        // - the force is justified because a miss means we are about to cold-prefill, so the scan
        // cost is negligible against it, and a peer's snapshot written <1s ago (within the throttle
        // window) is still found on this first request rather than only the next one.
        auto_index_refresh_locked(/*force=*/false);
        for (int attempt = 0; attempt < 2; ++attempt) {
            std::optional<auto_cache_entry> best;
            std::unordered_set<std::string> visited_paths;
            size_t boundary_entries = 0;
            size_t best_prefix = 0;
            for (uint32_t block : auto_idx.index_blocks) {
                const auto bhs = auto_block_hashes(req, (int) block, cur_fp.fp_model);
                for (size_t k = bhs.size(); k-- > 0; ) {
                    const auto range = auto_idx.by_boundary.equal_range(auto_boundary_key(block, bhs[k]));
                    for (auto it = range.first; it != range.second; ++it) {
                        ++boundary_entries;
                        if (excluded_path && it->second.state_path == *excluded_path) continue;
                        if (!visited_paths.insert(it->second.state_path).second) {
                            continue;
                        }
                        auto file = read_unified_snapshot(it->second.state_path, false);
                        if (!file || file->model != adaptive_model_identity->fingerprint() ||
                                (!common_prompt_cache_layout_reusable(file->layout, common_prompt_cache_layout(ctx_tgt)) &&
                                 !auto_convertible_q4_layout(file->layout) &&
                                 !auto_importable_kvarn_layout(file->layout)) ||
                                auto_index_block(file->index_block) != block) {
                            continue;
                        }
                        const bool remote_native = file->has_native_remote_marker && file->native_remote;
                        if (!server_native_slot::auto_candidate_fits_position_split(
                                native_split, remote_native, file->tokens.size(), split_p)) {
                            continue;
                        }
                        // A retry is deliberately narrower than ordinary
                        // lookup: a marked non-native snapshot or a legacy
                        // PURE KVarN snapshot, wholly within the local P.
                        if (excluded_path && !server_native_slot::local_fallback_eligible(native_split,
                                file->has_native_remote_marker, remote_native, file->tokens.size(), split_p,
                                adaptive_layout_is_pure_kvarn(file->layout))) continue;
                        // Pre-marker split-layout files can contain an RKVK
                        // owner from a different origin P, even when their
                        // token count is below the current P. Only pure
                        // KVarN and explicitly convertible Q4 layouts are
                        // safe legacy import candidates.
                        if (native_split && !file->has_native_remote_marker &&
                                !server_native_slot::legacy_auto_importable(file->tokens.size(), split_p,
                                    adaptive_layout_is_pure_kvarn(file->layout),
                                    auto_convertible_q4_layout(file->layout))) {
                            continue;
                        }
                        if (remote_native) {
                            if (!allow_native || !native_auto_restore_enabled() || !native_split ||
                                    file->layout != common_prompt_cache_layout(ctx_tgt) ||
                                    file->source_ctx != split_c ||
                                    file->native_split_p != split_p ||
                                    !server_native_slot::automatic_prefix(file->tokens, req)) {
                                continue;
                            }
                        } else if (native_split && !server_prefix_checkpoint_policy::checkpoint_geometry_compatible(
                                it->second.state_path, split_p, split_c)) {
                            continue;
                        }
                        // Managed MTP restore must end strictly before the
                        // request. Loading a state that already contains the
                        // complete request would require a recurrent rewind
                        // plan that is not represented by this target-only
                        // envelope. The pre-last prompt snapshot is the safe
                        // candidate; a shorter response snapshot remains
                        // eligible for a genuinely longer continuation.
                        if (ctx_dft && file->tokens.size() >= req.size()) {
                            continue;
                        }
                        size_t prefix = 0;
                        while (prefix < file->tokens.size() && prefix < req.size() &&
                                file->tokens[prefix] == req[prefix]) {
                            ++prefix;
                        }
                        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                                prefix != file->tokens.size()) {
                            continue;
                        }
                        if (prefix > best_prefix) {
                            best_prefix = prefix;
                            best = it->second;
                            best->native_candidate = remote_native;
                        }
                    }
                }
            }
            if (best) {
                SRV_DBG("auto-index lookup visited %zu unique snapshot paths (attempt=%d)\n",
                        visited_paths.size(), attempt + 1);
                if (std::getenv("LLAMA_TEST_SNAPSHOT_LOOKUP_TRACE")) {
                    SRV_INF("auto-index lookup trace: boundary_entries=%zu unique_paths=%zu payload_validation=deferred_to_selected_restore\n",
                            boundary_entries, visited_paths.size());
                }
                return best;
            }
            SRV_DBG("auto-index lookup visited %zu unique snapshot paths (attempt=%d)\n",
                    visited_paths.size(), attempt + 1);
            if (std::getenv("LLAMA_TEST_SNAPSHOT_LOOKUP_TRACE")) {
                SRV_INF("auto-index lookup trace: boundary_entries=%zu unique_paths=%zu payload_validation=deferred_to_selected_restore\n",
                        boundary_entries, visited_paths.size());
            }
            if (attempt == 0) {
                auto_index_refresh_locked(/*force=*/true); // miss -> rescan once before giving up
            }
        }
        return std::nullopt;
    }

    // After an LRU eviction (which deletes files silently - ours OR a peer process's), drop index
    // boundaries pointing at files that no longer exist, and forget them in indexed_files so a future
    // re-create can be re-indexed. Cheap stat per unique path; keeps index <-> disk consistent (invariant 4).
    // A lookup that races an eviction and finds a now-deleted file simply fails the load -> prefill.
    // CALLER MUST HOLD auto_idx.mtx.
    void auto_index_drop_missing_locked() {
        std::unordered_set<std::string> checked_paths;
        std::unordered_set<std::string> missing_paths;
        for (auto it = auto_idx.by_boundary.begin(); it != auto_idx.by_boundary.end(); ) {
            const std::string & path = it->second.state_path;
            if (checked_paths.insert(path).second) {
                std::error_code ec;
                if (!std::filesystem::exists(path, ec) || ec) {
                    missing_paths.insert(path);
                }
            }
            if (missing_paths.count(path)) {
                it = auto_idx.by_boundary.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = auto_idx.indexed_files.begin(); it != auto_idx.indexed_files.end(); ) {
            std::error_code ec;
            if (!std::filesystem::exists(*it, ec) || ec) {
                it = auto_idx.indexed_files.erase(it);
            } else {
                ++it;
            }
        }
        auto_idx.index_blocks.clear();
        for (const auto & item : auto_idx.by_boundary) {
            auto_idx.index_blocks.insert(auto_index_block(item.second.index_block));
        }
    }

    // Restore a canonical unified snapshot INTO `slot`. The native payload is
    // always installed by the same empty-context streaming reader as route
    // handoff; the footer/token manifest was already inspected by the caller.
    // On any failure the destination is cleared and the caller cold-prefills.
    // [TAG_SLOT_SAVE_CHECKPOINTS] Install the genuine context checkpoints persisted next to a
    // state file. A synthesized anchor carries the restored live state as payload, so a suffix
    // removal below it still needs a recurrent rollback the memory cannot do (n_rs_seq == 0).
    // Returns false (caller keeps the synthesized fallback) when the sidecar is absent, invalid
    // or carries no compatible checkpoint.
    bool load_slot_checkpoints_from_sidecar(server_slot & slot, const std::string & state_path) {
        if (!server_prefix_checkpoint_policy::may_load_sidecar(slot.position_split_p > 0, llama_n_seq_max(ctx_tgt))) {
            return false;
        }
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL &&
                ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
            return false;
        }
        if (params_base.n_ctx_checkpoints <= 0) {
            return false;
        }
        const std::string ckpt_sidecar = slot_checkpoints_sidecar_path(state_path);
        std::error_code ckpt_ec;
        if (!std::filesystem::exists(ckpt_sidecar, ckpt_ec)) {
            return false;
        }
        std::vector<adaptive_slot_checkpoint_blob> ckpt_blobs;
        std::vector<uint64_t> ckpt_epochs;
        uint64_t owner_epoch = 0;
        uint64_t owner_id = 0;
        std::string ckpt_error;
        if (!slot_checkpoints_read(ckpt_sidecar, 4ULL*1024*1024*1024, ckpt_blobs, ckpt_epochs, owner_epoch, owner_id, ckpt_error)) {
            SLT_WRN(slot, "ignoring state checkpoint sidecar: %s\n", ckpt_error.c_str());
            return false;
        }
        // Partial snapshots replay only into the exact owner epoch they were captured under.
        // The capture epoch travels per checkpoint (the memory epoch can advance between the
        // checkpoint creation and the save); adopt the NEWEST nonzero capture epoch, with the
        // save-time value as an informational fallback. Older checkpoints from another epoch
        // fail closed at replay (full reprocess), never a wrong state.
        uint64_t adopt_epoch = 0;
        for (size_t i = ckpt_epochs.size(); i-- > 0;) {
            if (ckpt_epochs[i] != 0) {
                adopt_epoch = ckpt_epochs[i];
                break;
            }
        }
        if (adopt_epoch == 0) {
            adopt_epoch = owner_epoch;
        }
        if (slot.position_split_p > 0) {
            // Dirty suffix history is in-memory only. A FULL reload proves the
            // save-time generation, not an older checkpoint's resident bytes.
            adopt_epoch = owner_epoch;
        }
        // Owner id first: every partial payload is owner-bound and the fresh
        // process has a different (process-random) id.
        const uint64_t id_now = llama_kvarn_state_owner_id_seq(ctx_tgt, slot.id);
        if (owner_id != 0 && owner_id != id_now) {
            if (llama_kvarn_adopt_state_owner_id_seq(ctx_tgt, slot.id, owner_id)) {
                SLT_INF(slot, "adopted durable checkpoint owner id %llu (was %llu)\n",
                        (unsigned long long) owner_id, (unsigned long long) id_now);
            } else {
                SLT_WRN(slot, "cannot adopt durable checkpoint owner id %llu (current %llu); replay may be refused\n",
                        (unsigned long long) owner_id, (unsigned long long) id_now);
            }
        }
        const uint64_t epoch_now = llama_kvarn_state_owner_epoch_seq(ctx_tgt, slot.id);
        if (adopt_epoch != 0 && adopt_epoch != epoch_now) {
            if (llama_kvarn_adopt_state_owner_epoch_seq(ctx_tgt, slot.id, adopt_epoch)) {
                SLT_INF(slot, "adopted durable checkpoint lineage epoch %llu (was %llu, save-time %llu)\n",
                        (unsigned long long) adopt_epoch, (unsigned long long) epoch_now,
                        (unsigned long long) owner_epoch);
            } else {
                SLT_WRN(slot, "cannot adopt durable checkpoint lineage epoch %llu (current %llu); replay may be refused\n",
                        (unsigned long long) adopt_epoch, (unsigned long long) epoch_now);
            }
        }
        std::list<std::shared_ptr<const common_prompt_checkpoint>> loaded;
        for (size_t i = 0; i < ckpt_blobs.size(); ++i) {
            if (slot.position_split_p > 0 &&
                    (owner_epoch == 0 || i >= ckpt_epochs.size() || ckpt_epochs[i] != owner_epoch)) {
                // Cannot reconstruct intervening dirty suffixes from a durable
                // sidecar. Keep only tickets captured in the FULL save epoch.
                continue;
            }
            auto & blob = ckpt_blobs[i];
            auto checkpoint = std::make_shared<common_prompt_checkpoint>();
            checkpoint->n_tokens           = blob.n_tokens;
            checkpoint->id_task            = blob.id_task;
            checkpoint->owner_epoch        = i < ckpt_epochs.size() ? ckpt_epochs[i] : 0;
            checkpoint->owner_id           = owner_id;
            checkpoint->pos_min            = blob.pos_min;
            checkpoint->pos_max            = blob.pos_max;
            checkpoint->flags_tgt          = (llama_state_seq_flags) blob.flags_tgt;
            checkpoint->flags_dft          = (llama_state_seq_flags) blob.flags_dft;
            checkpoint->layout_tgt         = blob.layout_tgt;
            checkpoint->layout_dft         = blob.layout_dft;
            checkpoint->attention_tgt      = blob.attention_tgt;
            checkpoint->attention_dft      = blob.attention_dft;
            checkpoint->retained_tgt       = blob.retained_tgt;
            checkpoint->retained_dft       = blob.retained_dft;
            checkpoint->retained_count_tgt = blob.retained_count_tgt;
            checkpoint->retained_count_dft = blob.retained_count_dft;
            checkpoint->draft_base_valid   = blob.draft_base_valid;
            checkpoint->model_tgt          = llama_get_model(ctx_tgt);
            checkpoint->instance_tgt       = llama_model_mtp_weights_get_info(checkpoint->model_tgt).model_instance;
            if (ctx_dft) {
                checkpoint->model_dft    = llama_get_model(ctx_dft);
                checkpoint->instance_dft = llama_model_mtp_weights_get_info(checkpoint->model_dft).model_instance;
            }
            checkpoint->data_tgt  = std::move(blob.data_tgt);
            checkpoint->data_dft  = std::move(blob.data_dft);
            checkpoint->data_spec = std::move(blob.data_spec);
            // reject stale or mismatched payloads instead of poisoning the search. NOTE: the
            // serialized PARTIAL_ONLY size legitimately varies with the live retained bounds, so
            // no exact-size comparison is possible here; set_data_ext validates the payload when
            // the checkpoint is actually restored.
            if (checkpoint->data_tgt.empty() ||
                    checkpoint->n_tokens > (int64_t) slot.prompt.tokens.size() ||
                    !checkpoint->compatible_tgt(ctx_tgt)) {
                continue;
            }
            if (!checkpoint->data_dft.empty() && (!ctx_dft || checkpoint->data_dft.size() !=
                    llama_state_seq_get_size_ext(ctx_dft, slot.id, checkpoint->flags_dft))) {
                checkpoint->clear_dft();
            }
            loaded.push_back(std::move(checkpoint));
        }
        if (loaded.empty()) {
            SLT_WRN(slot, "%s", "state sidecar carried no compatible checkpoint; synthesizing an anchor\n");
            return false;
        }
        slot.prompt.checkpoints = std::move(loaded);
        SLT_INF(slot, "loaded %zu durable context checkpoint(s) from the state sidecar\n",
                slot.prompt.checkpoints.size());
        return true;
    }

    bool do_slot_restore(server_slot & slot, const server_route_state_file & file,
                         const llama_tokens & expected_tokens) {
        if (file.tokens != expected_tokens || file.tokens.empty() ||
                file.tokens.size() > (size_t) slot.n_ctx || file.state_bytes == 0) {
            slot.prompt_clear();
            return false;
        }
        server_route_state_lease lease(file.state_path);
        if (!lease.acquired()) {
            slot.prompt_clear();
            return false;
        }
        llama_tokens tokens(file.tokens.size());
        size_t token_count = 0;
        const size_t nread = llama_state_seq_load_file_streaming(
            ctx_tgt, file.state_path.c_str(), slot.id, tokens.data(), tokens.size(), &token_count,
            file.state_bytes, file.state_checksum);
        if (nread != file.state_bytes || token_count != file.tokens.size() || tokens != expected_tokens ||
                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) != file.position) {
            slot.prompt_clear();
            return false;
        }
        slot.prompt.tokens.clear();
        slot.prompt.tokens.insert(file.tokens);
        slot.just_restored = true;

        // Hybrid/recurrent (and SWA) models cannot partially rewind a restored sequence, so a
        // usable context checkpoint is required to reuse this state for a divergent suffix.
        // [TAG_SLOT_SAVE_CHECKPOINTS] Prefer the genuine checkpoints persisted with the state:
        // a synthesized one carries the restored live state as payload and cannot rewind.
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
            if (!load_slot_checkpoints_from_sidecar(slot, file.state_path)) {
                const auto ckpt_pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                const auto ckpt_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                if (ckpt_pos_min >= 0 && params_base.n_ctx_checkpoints > 0) {
                    slot.prompt.checkpoints.clear();
                    create_checkpoint(slot, 0, ckpt_pos_min, ckpt_pos_max);
                }
            }
        }

        // The restored state's running distribution is unknown; invalidate any stale capture so a
        // later SLOT_SAVE cannot persist a mismatched sidecar.
        slot.logits_last.clear();
        slot.logits_last_n_tokens = -1;

        // Load the regenerate logits sidecar (FULL/RS) so an exact-prompt regenerate can emit the
        // first token without re-decoding into the restored recurrent state.
        slot.restored_logits.clear();
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            const bool embedded = server_route_state_read_logits(file, (uint32_t) nv, slot.restored_logits);
            if (!embedded) {
                // Compatibility for an old sidecar that has not yet been
                // adopted; new saves never create this second state format.
                slot_logits_read(file.state_path, nv, (uint32_t) token_count, slot.restored_logits);
            }
            if (!slot.restored_logits.empty()) {
                SLT_INF(slot, "loaded logits sidecar (%d vocab, %zu tokens) - regenerate fast-path armed\n", nv, token_count);
            }
        }
        return true;
    }

    // AUTO-RESTORE wrapper: byte-verify the candidate's persisted tokens against the request prefix
    // (invariant 2), confirm the fingerprint (invariant 3), then restore. Returns the verified prefix length
    // actually restored, or 0 if nothing was restored (caller keeps the in-memory prefill path).
    // `req` is the full request token-ID array; `n_keep_mem` is the in-memory match to beat.
    int auto_restore_into_slot(server_slot & slot, const auto_cache_entry & cand,
                               const llama_tokens & req, int n_keep_mem,
                               server_native_slot::automatic_restore_outcome * outcome = nullptr,
                               bool strict_local_fallback = false) {
        if (outcome) *outcome = cand.native_candidate ?
            server_native_slot::automatic_restore_outcome::native_preflight_rejected :
            server_native_slot::automatic_restore_outcome::no_retry;
        // Native remote pairs use the explicit reader and its cumulative RAM
        // admission. Never feed them to the generic rollback/restore path.
        const auto candidate = read_unified_snapshot(cand.state_path, false);
        if (!candidate) {
            return 0;
        }
        const bool is_native = candidate->has_native_remote_marker && candidate->native_remote;
        if (strict_local_fallback && !server_native_slot::local_fallback_eligible(
                llama_remote_native_kvarn_enabled(ctx_tgt), candidate->has_native_remote_marker,
                is_native, candidate->tokens.size(), server_effective_position_split_p(params_base),
                adaptive_layout_is_pure_kvarn(candidate->layout))) return 0;
        // A path can change between lookup and this read. Do not change the
        // selected kind or invoke a native loader for a local-only retry.
        if (is_native != cand.native_candidate) return 0;
        if (is_native) {
            if (!native_auto_restore_enabled() || !slot.task || slot.task->n_tokens_shared > 0 ||
                    candidate->tokens.size() <= size_t(std::max(0, n_keep_mem)) ||
                    !server_native_slot::automatic_prefix(candidate->tokens, req)) {
                return 0;
            }
            bool loader_called = false;
            const bool restored = restore_native_stream_slot(*slot.task, slot, &cand.state_path, &req, &loader_called);
            if (outcome && loader_called) *outcome = server_native_slot::automatic_restore_outcome::no_retry;
            return restored ? int(slot.prompt.tokens.size()) : 0;
        }
        const int64_t restore_started = ggml_time_us();
        const uint64_t workspace = adaptive_slot_saturating_add(
            48ULL * 1024 * 1024,
            adaptive_slot_saturating_mul((uint64_t) llama_n_ctx_seq(ctx_tgt), 512));
        adaptive_slot_cache_reservation reservation;
        if (workspace > adaptive_slot_ram_budget(params_base.cache_ram_mib) ||
                !reservation.acquire(prompt_cache.get(), (size_t) workspace, true)) {
            SLT_WRN(slot, "auto-restore refused by transient budget: workspace=%" PRIu64 "\n", workspace);
            return 0;
        }
        // Hold both shared stripes from metadata inspection through the native
        // streaming commit. A publisher can replace the pathname only after
        // this operation releases the reference, so checksum mismatch is not
        // the normal result of a legitimate concurrent write.
        server_route_state_lease reference(cand.state_path, server_route_state_lock_mode::reference);
        if (!reference.acquired()) {
            return 0;
        }
        // A local fallback verifies the entire state checksum under this
        // lease before any capture, clear, conversion or state load.
        auto file = read_unified_snapshot(cand.state_path, strict_local_fallback);
        // Re-check under the reference lease: the local fallback must never
        // follow a path that was replaced with a native pair after lookup.
        if (file && file->has_native_remote_marker && file->native_remote) return 0;
        if (file && strict_local_fallback && !server_native_slot::local_fallback_eligible(
                llama_remote_native_kvarn_enabled(ctx_tgt), file->has_native_remote_marker,
                file->native_remote, file->tokens.size(), server_effective_position_split_p(params_base),
                adaptive_layout_is_pure_kvarn(file->layout))) return 0;
        if (file && llama_remote_native_kvarn_enabled(ctx_tgt) && !file->has_native_remote_marker &&
                !server_native_slot::legacy_auto_importable(file->tokens.size(),
                    server_effective_position_split_p(params_base),
                    adaptive_layout_is_pure_kvarn(file->layout), auto_convertible_q4_layout(file->layout))) return 0;
        std::unique_ptr<server_route_state_lease> converted_reference;
        if (file && file->model == adaptive_model_identity->fingerprint() &&
                !common_prompt_cache_layout_reusable(file->layout, common_prompt_cache_layout(ctx_tgt))) {
            // The store may hold the branch point in a different convertible
            // representation (q4_0 -> KVarN when crossing into the xxlong
            // or xxxlong profile); the converter validates the source shape itself.
            if (auto_convertible_q4_layout(file->layout)) {
                const std::string converted = convert_route_snapshot(*file, &reference);
                if (!converted.empty()) {
                    converted_reference = std::make_unique<server_route_state_lease>(
                            converted, server_route_state_lock_mode::reference);
                    if (converted_reference->acquired()) {
                        auto converted_file = read_unified_snapshot(converted, false);
                        if (converted_file &&
                                converted_file->model == adaptive_model_identity->fingerprint() &&
                                common_prompt_cache_layout_reusable(converted_file->layout,
                                    common_prompt_cache_layout(ctx_tgt))) {
                            file = converted_file;
                            SLT_INF(slot, "auto-restore: converted cached snapshot %s (%zu tokens)\n",
                                    converted.c_str(), file->tokens.size());
                        }
                    }
                }
            }
        }
        if (file && file->model == adaptive_model_identity->fingerprint() &&
                !common_prompt_cache_layout_reusable(file->layout, common_prompt_cache_layout(ctx_tgt))) {
            // Native KVarN layout import. The streaming reader validates the
            // source framing, geometry and P/capacity; split->pure additionally
            // requires an empty overflow. A refusal returns a cache miss with
            // the destination intact, so the caller can prefill explicitly.
            if (auto_importable_kvarn_layout(file->layout)) {
                SLT_INF(slot, "auto-restore: importing KVarN snapshot %s (%zu tokens) "
                              "across native layouts\n",
                        cand.state_path.c_str(), file->tokens.size());
            } else {
                return 0; // invariant 3/4: incompatible or incomplete publication
            }
        } else if (!file || file->model != adaptive_model_identity->fingerprint() ||
                !common_prompt_cache_layout_reusable(file->layout, common_prompt_cache_layout(ctx_tgt))) {
            return 0; // invariant 3/4: incompatible or incomplete publication
        }
        const llama_tokens & disk_toks = file->tokens;
        // byte-verify: longest common prefix of the persisted tokens and the request (invariant 2).
        const size_t lim = std::min(disk_toks.size(), req.size());
        size_t v = 0;
        while (v < lim && disk_toks[v] == req[v]) {
            ++v;
        }
        // Only WHOLE-block prefixes are valid reuse lengths (hash boundaries).
        const int B = (int) auto_index_block(file->index_block);
        int n_keep_disk;
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
            // a FULL/recurrent/hybrid/SWA state cannot be PARTIALLY rewound -
            // do_slot_restore loads the ENTIRE L-token snapshot, and a later keep_first(n_past<L)
            // would issue a PARTIAL common_context_seq_rm that GGML_ABORTs the server (a FULL model's
            // llama_memory_seq_rm refuses a partial range). So we ONLY auto-restore a FULL snapshot
            // when the request diverges at or beyond the snapshot end (v == disk_toks.size(), i.e.
            // the whole snapshot is a verified prefix of the request). If the request diverges INSIDE
            // the snapshot, refuse and fall back to normal prefill - never restore a FULL snapshot we
            // would have to partially unwind. (No block-boundary clamp for FULL: only the exact whole
            // snapshot is a legal restore length here.)
            if (v != disk_toks.size()) {
                return 0;
            }
            n_keep_disk = (int) disk_toks.size();
        } else {
            // Attention (PART) models support per-token partial seq_rm, so a mid-snapshot divergence
            // is fine: claim the verified prefix clamped down to the last whole block boundary <= v.
            // An exact full-snapshot match keeps the whole snapshot length.
            if (v == disk_toks.size()) {
                n_keep_disk = (int) disk_toks.size();
            } else {
                n_keep_disk = (int) (v - (v % (size_t) B));
            }
        }
        if (n_keep_disk <= 0) {
            return 0;
        }
        // MARGIN gate (invariant 5): only pay a multi-GB load if disk strictly beats the
        // in-memory match by at least one block - never thrash a reload to save a few tokens.
        if (n_keep_disk < n_keep_mem + B) {
            return 0;
        }
        // The load MUST write into an empty sequence (loading on top of an
        // occupied recurrent/DeltaNet sequence is the crash this clear
        // exists for), so the resident state is captured first and restored
        // verbatim if the import is refused. Without this capture a rejected
        // import (above P, corrupt payload, integrity failure) would silently
        // DESTROY a previously populated destination instead of leaving it
        // untouched and falling back.
        // Shared with restore_impl: the mixed-state reader REJECTS a tmpfs spool
        // and mkstemp's into <TMPDIR>/beellama-mixed-state, so the spool must be
        // probed AND prepared before any capture is attempted.
        std::string spool_dir;
        if (!server_mixed_state_spool_dir(spool_dir)) {
            spool_dir.clear();
        }

        enum class capture_state { resident_empty, captured, failed };
        struct destination_guard {
            server_slot & slot;
            llama_context * ctx;
            llama_seq_id seq;
            server_prompt prompt_keep;
            std::vector<uint8_t> data;
            llama_pos pos = -1;
            capture_state state = capture_state::resident_empty;
            std::string spool;

            destination_guard(server_slot & s, llama_context * c, std::string spool_dir)
                : slot(s), ctx(c), seq(s.id), spool(std::move(spool_dir)) {
                // Fail-safe BEFORE any clear: the shared core decides residency
                // by POSITIONS and refuses mutation when the disk spool or the
                // resident capture is unavailable. Prompt/checkpoint metadata
                // stays with the slot.
                std::string err;
                if (!llama_state_rollback::spool_usable(spool, &err)) {
                    SRV_WRN("auto-restore rollback: %s; refusing before mutation\n", err.c_str());
                    state = capture_state::failed;
                    return;
                }
                bool had_resident = false;
                if (!llama_state_rollback::capture_resident(c, seq, data, &pos, &had_resident, &err)) {
                    SRV_WRN("auto-restore rollback: %s\n", err.c_str());
                    state = capture_state::failed;
                    return;
                }
                if (!had_resident) {
                    state = capture_state::resident_empty;
                    return;
                }
                prompt_keep = slot.prompt.clone();
                state = capture_state::captured;
            }

            // Safe to clear+load only when there is nothing resident, or the
            // resident state was captured and can be restored.
            bool may_mutate() const { return state != capture_state::failed; }

            enum class rollback_result { not_attempted, restored, lost };

            // Undo the clear + failed load. The clear runs FIRST and
            // unconditionally so a PARTIAL write from a refused restore is always
            // removed, including when the destination started empty.
            rollback_result rollback() {
                if (!slot.prompt_clear()) return rollback_result::lost;
                if (state == capture_state::resident_empty) {
                    return rollback_result::not_attempted; // nothing was resident
                }
                if (state == capture_state::failed) {
                    return rollback_result::lost;
                }
                // shared core: restore bytes + verify the watermark
                const auto r = llama_state_rollback::rollback_resident(ctx, seq, data, pos);
                if (r == llama_state_rollback::rollback_result::restored) {
                    slot.prompt = std::move(prompt_keep);
                    return rollback_result::restored;
                }
                data.clear();
                return rollback_result::lost;
            }
        } guard(slot, ctx_tgt, spool_dir);

        if (!guard.may_mutate()) {
            SLT_WRN(slot, "auto-restore: refusing candidate %s BEFORE any mutation: the resident "
                          "destination state could not be captured for rollback\n",
                    cand.state_path.c_str());
            return 0;
        }

        // Clear the slot's resident KV before loading the snapshot (mirror the restore-continue safe
        // fallback): seq removal + token/checkpoint clear so the restore writes into an empty seq.
        if (!slot.prompt_clear()) {
            if (outcome) *outcome = server_native_slot::automatic_restore_outcome::no_retry;
            return 0;
        }

        if (!do_slot_restore(slot, *file, disk_toks)) {
            // The import was refused. Roll the destination back to its previous
            // contents so the refusal is a pure no-op for the resident state.
            switch (guard.rollback()) {
                case destination_guard::rollback_result::restored:
                    SLT_WRN(slot, "auto-restore: candidate %s failed native streaming validation; "
                                  "destination rolled back and falling back to cold prefill\n",
                            cand.state_path.c_str());
                    break;
                case destination_guard::rollback_result::not_attempted:
                    SLT_WRN(slot, "auto-restore: candidate %s failed native streaming validation; "
                                  "destination was EMPTY beforehand, nothing to restore\n",
                            cand.state_path.c_str());
                    break;
                case destination_guard::rollback_result::lost:
                    SLT_WRN(slot, "auto-restore: candidate %s failed native streaming validation AND "
                                  "the resident destination state was LOST; it could not be put "
                                  "back, so the destination is NOT intact\n",
                            cand.state_path.c_str());
                    break;
            }
            return 0;
        }
        // do_slot_restore loaded the snapshot. For FULL models n_keep_disk == snapshot length (gated
        // above), so the existing regenerate / suffix-reuse path takes over with no partial
        // rewind. For attention models the request may diverge inside the snapshot; keep_first(n_past)
        // + a PARTIAL seq_rm then reprefills the divergent tail (supported for PART). The verified
        // prefix is what we claim as reused.
        // [FORK] MTP draft carry: the restored state covers only the target context; the resident
        // MTP carry is stale (or unset). Flag the slot so the fork's next-decode bootstrap path
        // re-syncs the carry from the decoded suffix (same mechanism as a target-only RAM cache hit).
        // NOTE: must be set for PART models too - the production Qwen3.8-27B-RCO runs with MTP and
        // a PART seq-rm type, and an un-synced carry breaks the next speculative process.
        // Gate on managed MTP: the bootstrap API (common_speculative_bootstrap) only works for
        // resident/managed MTP weights and returns false for unmanaged (embedded head) MTP, which
        // would deterministically 500 the first request after every disk restore. Unmanaged MTP
        // uses the legacy draft catch-up path instead (mirrors the checkpoint restore path).
        const bool mtp_managed =
            llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt)).managed;
        slot.bootstrap_pending = slot.can_speculate() && mtp_managed;
        slot.prompt_cache_source = "disk";
        slot.prompt_cache_reason = "unified_snapshot_restore";
        // Bump the snapshot's mtime so the LRU treats a reused-but-not-rewritten base snapshot as
        // recently-used (true LRU, not least-recently-written) - critical for the fan-out case where
        // many requests restore one hot base prefix. Best-effort; never errors the restore (invariant 4).
        auto_touch_unit(cand.state_path);
        SLT_INF(slot, "auto-restore: reused %d tokens from disk (in-memory match was %d), bytes=%zu restore_ms=%.3f workspace=%" PRIu64 ", file=%s\n",
                n_keep_disk, n_keep_mem, file->file_bytes, (ggml_time_us() - restore_started) / 1000.0,
                workspace, cand.state_path.c_str());
        return n_keep_disk;
    }

    void capture_slot_logits(server_slot & slot, int logits_index, bool store_for_cache = true) {
        bool test_capture = false;
#if defined(LLAMA_F4_TEST_LOGIT_CAPTURE)
        test_capture = std::getenv("F4_TEST_LOGIT_CAPTURE") != nullptr;
#endif
        if ((!auto_cache_enabled() && !test_capture) ||
                (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL &&
                 ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS) ||
                logits_index < 0) {
            return;
        }
        const float * logits = llama_get_logits_ith(slot.ctx_tgt, logits_index);
        if (!logits) {
            if (store_for_cache) {
                slot.logits_last.clear();
                slot.logits_last_n_tokens = -1;
            }
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
        if (store_for_cache) {
            slot.logits_last.assign(logits, logits + n_vocab);
            slot.logits_last_n_tokens = (int32_t) slot.prompt.tokens.size();
        }
#if defined(LLAMA_F4_TEST_LOGIT_CAPTURE)
    {
    char desc[256] = {0};
    llama_model_desc(model_tgt, desc, sizeof(desc));
    const std::string run_id    = getenv("F4_TEST_RUN_ID")  ? getenv("F4_TEST_RUN_ID")  : "";
    const std::string phase     = getenv("F4_TEST_PHASE")   ? getenv("F4_TEST_PHASE")   : "";
    const std::string build_id  = getenv("F4_TEST_BUILD_ID") ? getenv("F4_TEST_BUILD_ID") : "";
    // The numeric context/model configuration that MUST be identical in
    // both phases (the KV layout is recorded separately, because pure and
    // split are SUPPOSED to differ there).
    const std::string config_core =
        std::string("desc=") + desc +
        ";n_ctx="   + std::to_string(llama_n_ctx(ctx_tgt)) +
        ";n_seq="   + std::to_string(llama_n_seq_max(ctx_tgt)) +
        ";n_batch=" + std::to_string(llama_n_batch(ctx_tgt)) +
        ";n_ubatch="+ std::to_string(llama_n_ubatch(ctx_tgt)) +
        ";n_embd="  + std::to_string(llama_model_n_embd(model_tgt)) +
        ";n_layer=" + std::to_string(llama_model_n_layer(model_tgt)) +
        ";n_swa="   + std::to_string(llama_model_n_swa(model_tgt)) +
        ";n_params="+ std::to_string(llama_model_n_params(model_tgt));
    const std::string layout       = common_prompt_cache_layout(ctx_tgt);
    const std::string model_fp     = adaptive_model_identity ? adaptive_model_identity->fingerprint() : std::string();
    const std::string cache_source = slot.prompt_cache_source;
    const std::string cache_reason = slot.prompt_cache_reason;
    uint32_t capture_split_p = common_context_params_to_llama(params_base).kv_position_split_p;
    if (capture_split_p == 0 && getenv("LLAMA_KV_POSITION_SPLIT_P")) {
        capture_split_p = uint32_t(strtoul(getenv("LLAMA_KV_POSITION_SPLIT_P"), nullptr, 10));
    }
    const std::string remote       = std::string("split_p=") +
        std::to_string(capture_split_p) +
        std::string(";pos_max=") +
        std::to_string((long long) llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));
    f4_test_capture_binding bind;
    bind.run_id = &run_id; bind.phase = &phase; bind.build_id = &build_id;
    bind.model_fingerprint = &model_fp; bind.config_core = &config_core;
    bind.layout = &layout; bind.remote = &remote;
    bind.cache_source = &cache_source; bind.cache_reason = &cache_reason;
    bind.n_params = (uint64_t) llama_model_n_params(model_tgt);
    bind.n_ctx    = (uint32_t) llama_n_ctx(ctx_tgt);
    bind.n_vocab  = n_vocab;
    bind.pos_max  = (int64_t) llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
    bind.state_bytes = (uint64_t) llama_state_seq_get_size(ctx_tgt, slot.id);
    bind.logits_index = logits_index;
    const llama_tokens toks = slot.prompt.tokens.get_text_tokens();
    f4_test_logit_capture_checkpoint(bind, toks, logits, (size_t) n_vocab);
    }
#endif
    }

    // AUTO-SAVE: persist a slot's evaluated KV, keyed by its token-prefix block hash.
    // Route handoff and auto-cache use the same canonical native/footer snapshot. The optional
    // logits sidecar is an auxiliary regenerate fast-path, never an index key or a second state
    // format. Calls occur at prompt checkpoints (including the synchronized
    // split-prefix prefill boundary), completion or slot release/reassign;
    // never between sampled generation tokens.
    void ensure_auto_save_worker_started_locked() {
        if (!auto_save_async.worker.joinable()) {
            auto_save_async.stop = false;
            auto_save_async.worker = std::thread([this]() {
                auto_save_worker_loop();
            });
        }
    }

    void stop_auto_save_worker() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(auto_save_async.mtx);
            if (!auto_save_async.worker.joinable()) {
                return;
            }
            auto_save_async.stop = true;
            auto_save_async.cv.notify_all();
            to_join = std::move(auto_save_async.worker);
        }
        if (to_join.joinable()) {
            to_join.join();
        }
        {
            std::lock_guard<std::mutex> lk(auto_save_async.mtx);
            auto_save_async.stop = false;
        }
    }

    void auto_save_worker_loop() {
        for (;;) {
            auto_save_async_job job;
            {
                std::unique_lock<std::mutex> lk(auto_save_async.mtx);
                auto_save_async.cv.wait(lk, [this]() {
                    return auto_save_async.stop || !auto_save_async.queue.empty();
                });
                if (auto_save_async.queue.empty()) {
                    if (auto_save_async.stop) {
                        break;
                    }
                    continue;
                }
                job = std::move(auto_save_async.queue.front());
                auto_save_async.queue.pop_front();
                auto_save_async.queued_bytes -= std::min(auto_save_async.queued_bytes, job.payload_bytes);
                auto_save_async.active_bytes += job.payload_bytes;
            }

            const auto finish_job = [&]() {
                std::lock_guard<std::mutex> lk(auto_save_async.mtx);
                auto_save_async.active_bytes -= std::min(auto_save_async.active_bytes, job.payload_bytes);
                auto_save_async.inflight_paths.erase(job.captured.path);
            };

            try {
                const int64_t io_started = ggml_time_us();
                bool persisted = false;
                bool index_entry = false;
                size_t nwrite = 0;

                {
                    server_route_state_store_lock store(job.store_dir,
                            server_route_state_store_lock_mode::exclusive);
                    if (!store.acquired()) {
                        SRV_WRN("auto-save async skipped: unified snapshot store is unavailable (%s)\n",
                                job.store_dir.c_str());
                    } else {
                        bool already_exists = false;
                        std::error_code exists_ec;
                        if (std::filesystem::exists(job.captured.path, exists_ec) && !exists_ec) {
                            try {
                                const auto existing = server_route_state_read(
                                        job.captured.path, job.max_store_bytes, job.max_store_tokens, false, &store);
                                if (existing.model == job.current_model &&
                                        common_prompt_cache_layout_reusable(existing.layout, job.current_layout) &&
                                        existing.tokens == job.captured.tokens) {
                                    already_exists = true;
                                    index_entry = true;
                                }
                            } catch (const std::exception &) {
                                already_exists = false;
                            }
                        }

                        if (!already_exists) {
                            auto limit_plan = std::make_shared<unified_snapshot_limit_plan>();
                            limit_plan->dir = job.store_dir;
                            limit_plan->store_lock = &store;
                            limit_plan->just_written = job.captured.path;
                            limit_plan->max_count = job.max_count;
                            limit_plan->max_bytes = job.max_bytes;
                            nwrite = server_route_state_publish_captured(job.captured,
                                    [limit_plan](uint64_t incoming) { return limit_plan->prepare(incoming); },
                                    [limit_plan]() { return limit_plan->commit(); }, &store, nullptr);
                            persisted = true;
                            index_entry = true;
                        }
                    }
                }

                if (index_entry) {
                    std::lock_guard<std::mutex> lk(auto_idx.mtx);
                    auto_cache_entry e{
                        job.captured.path,
                        (uint32_t) job.captured.tokens.size(),
                        job.block,
                        job.current_model,
                        job.current_layout
                    };
                    if (!auto_idx.indexed_files.count(job.captured.path)) {
                        for (uint64_t bh : job.block_hashes) {
                            auto_index_insert_locked(job.block, bh, e);
                        }
                        auto_idx.indexed_files.insert(job.captured.path);
                    }
                    auto_index_drop_missing_locked();
                    std::error_code mec;
                    const auto dmt = std::filesystem::last_write_time(job.store_dir, mec);
                    if (!mec) {
                        auto_idx.dir_mtime = dmt;
                    }
                }

                if (persisted) {
                    LOG_INF("slot %12.*s: id %2d | task %d | auto-save: persisted unified snapshot reason=%s tokens=%zu bytes=%zu save_ms=%.3f workspace=%" PRIu64 " path=%s capture_ms=%.3f\n",
                            12, "auto_save_sl", job.id_slot, job.id_task,
                            job.reason.c_str(), job.captured.tokens.size(), nwrite,
                            (ggml_time_us() - io_started) / 1000.0, job.workspace,
                            job.captured.path.c_str(), job.capture_ms);
                }
            } catch (const std::exception & error) {
                SRV_WRN("auto-save async: unified snapshot failed safely: %s\n", error.what());
            }

            finish_job();
        }
    }

    void auto_save_slot_if_useful(server_slot & slot, const char * reason = "discard",
            bool split_prefix = false) {
        if (llama_remote_native_kvarn_transient_active_seq(ctx_tgt, slot.id) ||
                (slot.position_split_p > 0 && llama_remote_native_kvarn_enabled(ctx_tgt) &&
                 llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) >= int64_t(slot.position_split_p))) {
            // The unified auto-cache restore path has no native-restore RAM
            // reservation or native owner admission. Native overflow is
            // captured only by the explicit API and, when
            // LLAMA_NATIVE_SNAPSHOT_AUTO_SAVE=1, by
            // auto_save_native_stream_slot() using the same explicit publisher.
            SLT_DBG(slot, "%s", "auto-save skipped: native KVarN overflow requires explicit native streaming slots\n");
            return;
        }
        if (!auto_cache_enabled()) {
            return; // off by default
        }
        if (!adaptive_model_identity) {
            SLT_DBG(slot, "%s", "auto-save skipped: unified snapshot identity is unavailable\n");
            return;
        }
        const int64_t save_started = ggml_time_us();
        const uint64_t workspace = adaptive_slot_saturating_add(
            16ULL * 1024 * 1024,
            adaptive_slot_saturating_mul((uint64_t) llama_n_ctx_seq(ctx_tgt), 16));
        adaptive_slot_cache_reservation reservation;
        if (workspace > adaptive_slot_ram_budget(params_base.cache_ram_mib) ||
                !reservation.acquire(prompt_cache.get(), (size_t) workspace)) {
            SLT_WRN(slot, "auto-save refused by transient budget: workspace=%" PRIu64 "\n", workspace);
            return;
        }
        // exclusions reuse the existing guards. NOTE: an idle slot has already been reset(), so
        // `slot.task` is null here - the just-finished task survives as `slot.task_prev`. Use it for
        // the generative check (COMPLETION/INFILL only). Gate on the PER-REQUEST `has_media()` (not
        // the server-wide has_mtmd/mctx) so an --mmproj server still persists its text-only turns;
        // a turn carrying an image (has_media()==true) is skipped - exactly correct, since token-ids
        // alone cannot identify image content.
        const auto & wtask = slot.task ? slot.task : slot.task_prev;
        if (!wtask || !wtask->need_sampling() || !wtask->params.cache_prompt || slot.prompt.tokens.has_media()) {
            return;
        }
        // The fingerprint captures the GLOBAL LoRA set; refuse to persist a snapshot taken under a
        // per-request adapter override that differs from it (invariant 3). (Conservative: a future version
        // could fold the slot's adapters into the snapshot fingerprint instead.)
        if (!are_lora_equal(slot.lora, params_base.lora_adapters)) {
            return;
        }
        // get_text_tokens() (not get_tokens()): media-safe accessor that never trips the
        // get_tokens() media assertion under mmproj. For this no-media prompt (has_media()
        // false, guarded above) it equals the full token-id prefix, so the persisted token stream
        // and the block-hash key are byte-identical to what a text-only server would write.
        const llama_tokens toks = slot.prompt.tokens.get_text_tokens();
        const uint32_t block = auto_index_block(params_base.slot_save_block);
        if (toks.size() < block) {
            return; // < 1 block: not worth a multi-GB write
        }
        const auto bhs = auto_block_hashes(toks, (int) block, cur_fp.fp_model);
        if (bhs.empty()) {
            return;
        }
        uint64_t full_hash = bhs.back();
        for (size_t i = toks.size() - toks.size() % block; i < toks.size(); ++i) {
            full_hash = auto_hash_mix(full_hash, toks[i]);
        }
        const std::string current_model = adaptive_model_identity->fingerprint();
        const std::string current_layout = common_prompt_cache_layout(ctx_tgt);
        std::string fname = auto_state_filename(full_hash, toks.size());
        if (split_prefix) {
            // Do not overwrite a pure snapshot of the same tokens or a split
            // snapshot from another geometry. The index scans all .bin files.
            char suffix[96];
            snprintf(suffix, sizeof(suffix), "-split-%u-%u-%016" PRIx64 ".bin",
                    slot.position_split_p, llama_n_ctx_seq(ctx_tgt),
                    XXH64(current_layout.data(), current_layout.size(), 0));
            fname.replace(fname.size() - 4, 4, suffix);
            // The common layout does not encode P/C: only deduplicate a
            // split file bearing our geometry, or a valid pure import.
            if (const auto existing = auto_index_lookup(toks)) {
                if (const auto verified = read_unified_snapshot(existing->state_path, true);
                        verified && verified->tokens == toks &&
                        (existing->state_path == fname || adaptive_layout_is_pure_kvarn(verified->layout))) {
                    return;
                }
            }
        } else {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            if (auto_idx.indexed_files.count(fname)) {
                return;
            }
        }
        {
            std::lock_guard<std::mutex> lk(auto_save_async.mtx);
            if (auto_save_async.inflight_paths.count(fname)) {
                return;
            }
        }

        const bool async_eligible =
            !llama_remote_native_kvarn_transient_active(ctx_tgt) &&
            !llama_remote_disk_snapshot_enabled(ctx_tgt);
        if (async_eligible) {
            const size_t est_bytes = llama_state_seq_get_size(ctx_tgt, slot.id);
            if (est_bytes < 8) {
                return;
            }
            if (est_bytes > AUTO_SAVE_ASYNC_MAX_SINGLE_BYTES) {
                SLT_WRN(slot, "auto-save async skipped: snapshot size %zu exceeds async RAM cap\n", est_bytes);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(auto_save_async.mtx);
                while (!auto_save_async.queue.empty() &&
                        (auto_save_async.queue.size() >= AUTO_SAVE_ASYNC_MAX_PENDING_JOBS ||
                         auto_save_async.active_bytes + auto_save_async.queued_bytes + est_bytes > AUTO_SAVE_ASYNC_MAX_INFLIGHT_BYTES)) {
                    auto dropped = std::move(auto_save_async.queue.front());
                    auto_save_async.queue.pop_front();
                    auto_save_async.queued_bytes -= std::min(auto_save_async.queued_bytes, dropped.payload_bytes);
                    auto_save_async.inflight_paths.erase(dropped.captured.path);
                }
                if ((auto_save_async.active_bytes > 0 || !auto_save_async.queue.empty()) &&
                        auto_save_async.active_bytes + auto_save_async.queued_bytes + est_bytes > AUTO_SAVE_ASYNC_MAX_INFLIGHT_BYTES) {
                    SLT_WRN(slot, "auto-save async skipped: background writer busy (active=%zu queued=%zu incoming=%zu)\n",
                            auto_save_async.active_bytes, auto_save_async.queued_bytes, est_bytes);
                    return;
                }
            }
            const std::vector<float> * logits =
                !split_prefix && slot.logits_last_n_tokens == (int32_t) toks.size() && !slot.logits_last.empty()
                    ? &slot.logits_last : nullptr;
            auto_save_async_job job;
            if (!server_route_state_capture(ctx_tgt, slot.id, toks, *adaptive_model_identity,
                    fname, auto_store_max_bytes(), block, logits,
                    job.captured, AUTO_SAVE_ASYNC_MAX_SINGLE_BYTES)) {
                return;
            }
            job.capture_ms = (ggml_time_us() - save_started) / 1000.0;
            job.block_hashes = bhs;
            job.reason = reason ? reason : "discard";
            job.store_dir = params_base.slot_save_path;
            job.current_model = current_model;
            job.current_layout = current_layout;
            job.max_count = params_base.slot_save_max_count;
            job.max_bytes = params_base.slot_save_max_bytes;
            job.max_store_bytes = auto_store_max_bytes();
            job.max_store_tokens = auto_store_max_tokens();
            job.block = block;
            job.workspace = workspace;
            job.payload_bytes = job.captured.raw_state.size() + job.captured.logits.size() * sizeof(float);
            job.id_slot = slot.id;
            job.id_task = wtask->id;
            job.split_prefix = split_prefix;
            const double capture_ms = job.capture_ms;
            const size_t payload_bytes = job.payload_bytes;
            {
                std::lock_guard<std::mutex> lk(auto_save_async.mtx);
                if (auto_save_async.stop || auto_save_async.inflight_paths.count(fname)) {
                    return;
                }
                while (!auto_save_async.queue.empty() &&
                        (auto_save_async.queue.size() >= AUTO_SAVE_ASYNC_MAX_PENDING_JOBS ||
                         auto_save_async.active_bytes + auto_save_async.queued_bytes + payload_bytes > AUTO_SAVE_ASYNC_MAX_INFLIGHT_BYTES)) {
                    auto dropped = std::move(auto_save_async.queue.front());
                    auto_save_async.queue.pop_front();
                    auto_save_async.queued_bytes -= std::min(auto_save_async.queued_bytes, dropped.payload_bytes);
                    auto_save_async.inflight_paths.erase(dropped.captured.path);
                }
                if ((auto_save_async.active_bytes > 0 || !auto_save_async.queue.empty()) &&
                        auto_save_async.active_bytes + auto_save_async.queued_bytes + payload_bytes > AUTO_SAVE_ASYNC_MAX_INFLIGHT_BYTES) {
                    SLT_WRN(slot, "auto-save async skipped: background writer busy after capture (active=%zu queued=%zu incoming=%zu)\n",
                            auto_save_async.active_bytes, auto_save_async.queued_bytes, payload_bytes);
                    return;
                }
                auto_save_async.inflight_paths.insert(fname);
                auto_save_async.queued_bytes += payload_bytes;
                auto_save_async.queue.push_back(std::move(job));
                ensure_auto_save_worker_started_locked();
            }
            auto_save_async.cv.notify_one();
            SLT_INF(slot, "auto-save: queued unified snapshot reason=%s tokens=%zu bytes=%zu capture_ms=%.3f workspace=%" PRIu64 " path=%s\n",
                    reason, toks.size(), payload_bytes, capture_ms, workspace, fname.c_str());
            return;
        }

        std::error_code exists_ec;
        if (std::filesystem::exists(fname, exists_ec)) {
            if (auto existing = read_unified_snapshot(fname); existing &&
                    existing->model == current_model &&
                    common_prompt_cache_layout_reusable(existing->layout, current_layout) &&
                    existing->tokens == toks) {
                return; // deterministic same-prefix publication already exists
            }
        }

        // Serialize budget decisions with every other publisher. The common
        // writer invokes the preflight before exposing the pathname and
        // commits victims while the store lock is still held; no reader pin is
        // needed during that atomic write window.
        {
            server_route_state_store_lock store(params_base.slot_save_path,
                    server_route_state_store_lock_mode::exclusive);
            if (!store.acquired()) {
                SLT_WRN(slot, "auto-save skipped: unified snapshot store is unavailable (%s)\n",
                        params_base.slot_save_path.c_str());
                return;
            }
            // Another process may have completed this exact publication while
            // we waited for the store lock. Do not write it a second time.
            if (split_prefix && std::filesystem::exists(fname, exists_ec) && !exists_ec) {
                if (const auto existing = read_unified_snapshot(fname, true, &store);
                        existing && existing->model == current_model &&
                        common_prompt_cache_layout_reusable(existing->layout, current_layout) &&
                        existing->tokens == toks) {
                    return;
                }
            }
            auto limit_plan = std::make_shared<unified_snapshot_limit_plan>();
            limit_plan->dir = params_base.slot_save_path;
            limit_plan->store_lock = &store;
            limit_plan->just_written = fname;
            limit_plan->max_count = params_base.slot_save_max_count;
            limit_plan->max_bytes = params_base.slot_save_max_bytes;
            const std::vector<float> * logits =
                !split_prefix && slot.logits_last_n_tokens == (int32_t) toks.size() && !slot.logits_last.empty()
                    ? &slot.logits_last : nullptr;
            try {
                const size_t nwrite = server_route_state_save(ctx_tgt, slot.id, toks, *adaptive_model_identity,
                        fname, auto_store_max_bytes(), block, logits,
                        [limit_plan](uint64_t incoming) { return limit_plan->prepare(incoming); },
                        [limit_plan]() { return limit_plan->commit(); }, &store, nullptr);
                {
                    std::lock_guard<std::mutex> lk(auto_idx.mtx);
                    auto_cache_entry e{ fname, (uint32_t) toks.size(), block, current_model, current_layout };
                    if (!auto_idx.indexed_files.count(fname)) {
                        for (uint64_t bh : bhs) {
                            auto_index_insert_locked(block, bh, e);
                        }
                    }
                    auto_idx.indexed_files.insert(fname); // remember our own write
                }
                SLT_INF(slot, "auto-save: persisted unified snapshot reason=%s tokens=%zu bytes=%zu save_ms=%.3f workspace=%" PRIu64 " path=%s\n",
                        reason, toks.size(), nwrite, (ggml_time_us() - save_started) / 1000.0,
                        workspace, fname.c_str());
            } catch (const std::exception & error) {
                SLT_WRN(slot, "auto-save: unified snapshot failed safely: %s\n", error.what());
            }
        }
        // Reconcile index with what the LRU kept (ours or a peer's) AND adopt the post-write dir
        // mtime as our scan baseline - both under ONE lock. Re-baselining here means OUR OWN
        // save+evict does not make the next lookup think a PEER changed the dir (which would force a
        // redundant full re-scan); a real peer write afterwards bumps the mtime again -> still
        // detected. CALLER holds no lock here.
        {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            auto_index_drop_missing_locked();
            std::error_code mec;
            const auto dmt = std::filesystem::last_write_time(params_base.slot_save_path, mec);
            if (!mec) {
                auto_idx.dir_mtime = dmt;
            }
        }
    }

    // Capture a prompt branch point before generation appends its response. For
    // managed MTP the pre-last hook below stores N-1, so the final prompt token
    // is a real suffix decode that can bootstrap draft/carry without rewinding
    // a recurrent state. FULL/no-MTP keeps the complete prompt and may embed
    // last-prompt logits in the same canonical file.
    void auto_save_prompt_prefix_checkpoint(server_slot & slot) {
        if (auto_cache_enabled() && ctx_dft && slot.can_speculate()) {
            auto_save_slot_if_useful(slot, "prompt-prefix");
        }
    }

    void auto_save_prompt_checkpoint(server_slot & slot) {
        if (auto_cache_enabled() && (!ctx_dft || !slot.can_speculate())) {
            auto_save_slot_if_useful(slot, "prompt");
        }
    }

    // Persist a just-finished slot's KV to the disk auto cache at task completion, so a cold
    // process can reuse the snapshot from the very first request on (not only when the slot is
    // evicted). Off by default; all correctness gates live in auto_save_slot_if_useful.
    void auto_save_on_completion(server_slot & slot) {
        if (native_auto_save_enabled()) {
            auto_save_native_stream_slot(slot);
        }
        if (auto_cache_enabled()) {
            auto_save_slot_if_useful(slot);
        }
    }

    // Opt-in automatic capture of a resident native overflow. Exactly "1" turns
    // it on; every other value keeps the historical explicit-only behaviour.
    // The store must be configured; both facts are part of the decision helper.
    bool native_auto_save_enabled() const {
        const char * value = std::getenv("LLAMA_NATIVE_SNAPSHOT_AUTO_SAVE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }

    // Content-addressed automatic name: model identity prefix, split geometry,
    // target context size and the exact evaluated token prefix. Repeating a
    // capture maps to the same name, so the no-overwrite preflight refuses
    // instead of replacing a published host/Xbox pair.
    std::string native_auto_state_filename(const server_slot & slot, const llama_tokens & tokens) const {
        const uint32_t split_p = slot.position_split_p;
        const uint32_t ctx_seq = llama_n_ctx_seq(ctx_tgt);
        XXH64_state_t hash;
        XXH64_reset(&hash, 0);
        XXH64_update(&hash, &split_p, sizeof(split_p));
        XXH64_update(&hash, &ctx_seq, sizeof(ctx_seq));
        if (!tokens.empty()) {
            XXH64_update(&hash, tokens.data(), tokens.size() * sizeof(llama_token));
        }
        const uint64_t prefix = XXH64_digest(&hash);
        const std::string fingerprint = adaptive_model_identity->fingerprint();
        char name[128];
        snprintf(name, sizeof(name), "native-auto-%.16s-%08x-%016" PRIx64 "-%zu.bin",
                fingerprint.c_str(), split_p, prefix, tokens.size());
        return (std::filesystem::path(params_base.slot_save_path) / name).string();
    }

    // Runs only after a request completed successfully and before the slot is
    // released. It never turns that success into an error: every refusal is a
    // single log line and the slot state is left untouched.
    void auto_save_native_stream_slot(server_slot & slot) {
        server_native_slot::automatic_save_facts facts;
        facts.opt_in              = native_auto_save_enabled();
        facts.store_configured    = !params_base.slot_save_path.empty();
        facts.request_completed   = slot.task != nullptr;
        facts.request_persistable = slot.task != nullptr && slot.task->need_sampling() &&
                slot.task->params.cache_prompt && !slot.prompt.tokens.has_media();
        facts.slot_quiescent      = slot.is_processing() && slot.state == SLOT_STATE_GENERATING;
        facts.native_overflow     = ctx_tgt != nullptr &&
                llama_remote_native_kvarn_transient_active_seq(ctx_tgt, slot.id);
        auto skip = server_native_slot::automatic_save_decision(facts);
        if (skip != server_native_slot::automatic_save_skip::none) {
            SLT_INF(slot, "auto-save native overflow skipped: %s\n",
                    server_native_slot::automatic_save_skip_name(skip));
            return;
        }
        const auto & task = *slot.task;
        const auto started = ggml_time_us();
        // Reuse the explicit path: identical target-only/MTP, identity, RAM
        // reservation and size validation, then the same store-locked
        // append-only publication. The staging reservation is released when it
        // goes out of scope on every path below.
        try {
            const auto staging = stage_native_stream_slot(task, slot, true);
            if (!staging.ok) {
                SLT_INF(slot, "auto-save native overflow skipped: %s (%s)\n",
                        server_native_slot::automatic_save_skip_name(staging.failure.refusal),
                        staging.failure.error.c_str());
                return;
            }
            const std::string destination = native_auto_state_filename(slot, staging.tokens);
            native_stream_publication publication;
            native_stream_failure failure;
            if (!publish_native_stream_slot(slot, staging, destination, true, publication, failure)) {
                SLT_INF(slot, "auto-save native overflow skipped: %s (%s)\n",
                        server_native_slot::automatic_save_skip_name(failure.refusal),
                        failure.error.c_str());
                return;
            }
            SLT_INF(slot, "auto-save native overflow: published tokens=%zu bytes=%zu save_ms=%.3f path=%s\n",
                    publication.n_tokens, publication.n_bytes,
                    (ggml_time_us() - started) / 1000.0, destination.c_str());
        } catch (const std::exception & err) {
            // Never turn the completed request into an error.
            SLT_WRN(slot, "auto-save native overflow failed safely: %s\n", err.what());
        } catch (...) {
            SLT_WRN(slot, "%s", "auto-save native overflow failed safely\n");
        }
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            gpu_power.on_sleeping(true);
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
            if (!gpu_power.init({
                    params_base.gpu_power_prefill,
                    params_base.gpu_power_decode,
                    params_base.gpu_mem_clock_decode,
                    params_base.gpu_mem_clock_prefill,
                    params_base.gpu_power_device,
                    server_gpu_power_backend_from_string(params_base.gpu_power_backend),
                    params_base.gpu_fabric_state,
                    params_base.apu_tdp,
                    params_base.amd_sclk_decode,
                    params_base.amd_sclk_prefill,
                    params_base.gpu_power_amd_device,
                })) {
                GGML_ABORT("failed to reinitialize GPU power governor after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        const bool is_resume = sleeping;
        if (is_resume && params.remote_attn_min_ctx_size > 0) {
            // params_base holds the active profile's route, which is intentionally
            // empty in low-context profiles. Rehydrate the configured route before
            // validation; apply_profile_params will disable it again if needed.
            params.remote_attn_host = adaptive_remote_attn_host;
            params.remote_attn_port = adaptive_remote_attn_port;
            params.remote_attn_prefill = adaptive_remote_attn_prefill;
            params.remote_attn_cache_type_k = adaptive_remote_attn_cache_type_k;
            params.remote_attn_cache_type_v = adaptive_remote_attn_cache_type_v;
        }
        if (const std::string error = common_context_adaptive_normalize(params); !error.empty()) {
            SRV_ERR("invalid adaptive context configuration: %s\n", error.c_str());
            return false;
        }
        if (const std::string error = common_context_prepare_devices(params); !error.empty()) {
            SRV_ERR("invalid adaptive context device selection: %s\n", error.c_str());
            return false;
        }

        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool adaptive = common_context_is_adaptive(params);
        const int32_t requested_long_ctx = adaptive_long_ctx > 0 ? adaptive_long_ctx : params.n_ctx;

        std::optional<server_model_identity> prepared_identity;
        bool capture_identity = false;
#if defined(LLAMA_F4_TEST_LOGIT_CAPTURE)
        capture_identity = std::getenv("F4_TEST_LOGIT_CAPTURE") != nullptr;
#endif
        const bool native_multislot_snapshots = !adaptive && params.n_parallel > 1 &&
                !params.slot_save_path.empty() && server_effective_position_split_p(params) > 0 &&
                !params.remote_attn_host.empty() &&
                common_resolve_remote_native_companion(params) != LLAMA_REMOTE_COMPANION_NONE;
        if (adaptive || params.slot_save_auto || capture_identity || native_multislot_snapshots ||
                std::getenv("LLAMA_SERVER_ROUTER_STATE")) {
            adaptive_model_identity.reset();
            try {
                prepared_identity.emplace(server_model_identity::prepare(params.model.path, params.kv_overrides));
                if (adaptive && !params.mmproj.path.empty()) {
                    prepared_identity->mark_adaptive_vision();
                }
            } catch (const std::exception & error) {
                SRV_ERR("failed to prepare adaptive model identity: %s\n", error.what());
                return false;
            }
        } else {
            adaptive_model_identity.reset();
        }

        params_base = params;
        if (!is_resume) {
            adaptive_remote_attn_host = params.remote_attn_host;
            adaptive_remote_attn_port = params.remote_attn_port;
            adaptive_remote_attn_prefill = params.remote_attn_prefill;
            adaptive_remote_attn_cache_type_k = params.remote_attn_cache_type_k;
            adaptive_remote_attn_cache_type_v = params.remote_attn_cache_type_v;
            adaptive_remote_native_companion = common_resolve_remote_native_companion(params);
            adaptive_p_min_base = params.speculative.draft.p_min;
        }
        if (!common_speculative_resolve_dflash_draft_n_max(
                    params_base.speculative,
                    params_base.speculative.draft.mparams.path)) {
            SRV_ERR("%s", "failed to resolve the omitted DFlash draft maximum\n");
            return false;
        }

        if (adaptive) {
            adaptive_draft_n_medium = params.speculative.draft.n_max;
            adaptive_draft_n_short  = params.spec_draft_n_max_short;
            adaptive_draft_n_long   = params.spec_draft_n_max_long;
            adaptive_p_min_short    = params.spec_draft_p_min_short;
            adaptive_p_min_medium   = params.spec_draft_p_min_medium;
            adaptive_p_min_long     = params.spec_draft_p_min_long;
            adaptive_p_min_xlong    = params.spec_draft_p_min_xlong;
            adaptive_p_min_xxlong   = params.spec_draft_p_min_xxlong;
            adaptive_p_min_xxxlong  = params.spec_draft_p_min_xxxlong;
            adaptive_batch_short    = params.batch_size_short > 0 ? params.batch_size_short : params.n_batch;
            adaptive_ubatch_short   = params.ubatch_size_short > 0 ? params.ubatch_size_short : params.n_ubatch;
            adaptive_cache_type_k_short = params.cache_type_k_short;
            adaptive_cache_type_v_short = params.cache_type_v_short;
            adaptive_kvarn_short    = params.kvarn_short;
            adaptive_cache_kvarn_bits_k_short = params.cache_kvarn_bits_k_short;
            adaptive_cache_kvarn_bits_v_short = params.cache_kvarn_bits_v_short;

            adaptive_batch_medium   = params.batch_size_medium > 0 ? params.batch_size_medium : params.n_batch;
            adaptive_ubatch_medium  = params.ubatch_size_medium > 0 ? params.ubatch_size_medium : params.n_ubatch;
            adaptive_cache_type_k_medium = params.cache_type_k_medium;
            adaptive_cache_type_v_medium = params.cache_type_v_medium;
            adaptive_kvarn_medium   = params.kvarn_medium;
            adaptive_cache_kvarn_bits_k_medium = params.cache_kvarn_bits_k_medium;
            adaptive_cache_kvarn_bits_v_medium = params.cache_kvarn_bits_v_medium;

            adaptive_batch_long     = params.batch_size_long > 0 ? params.batch_size_long : 256;
            adaptive_ubatch_long    = params.ubatch_size_long > 0 ? params.ubatch_size_long : 256;
            adaptive_cache_type_k_long = params.cache_type_k_long != GGML_TYPE_COUNT
                ? params.cache_type_k_long : params.cache_type_k;
            adaptive_cache_type_v_long = params.cache_type_v_long != GGML_TYPE_COUNT
                ? params.cache_type_v_long : params.cache_type_v;
            adaptive_kvarn_long     = params.cache_type_k_long != GGML_TYPE_COUNT
                ? params.kvarn_long : params.kvarn;
            adaptive_cache_kvarn_bits_k_long = params.cache_type_k_long != GGML_TYPE_COUNT
                ? params.cache_kvarn_bits_k_long : params.cache_kvarn_bits_k;
            adaptive_cache_kvarn_bits_v_long = params.cache_type_v_long != GGML_TYPE_COUNT
                ? params.cache_kvarn_bits_v_long : params.cache_kvarn_bits_v;
            adaptive_batch_xlong    = params.batch_size_xlong > 0 ? params.batch_size_xlong : params.n_batch;
            adaptive_ubatch_xlong   = params.ubatch_size_xlong > 0 ? params.ubatch_size_xlong : params.n_ubatch;
            adaptive_draft_n_xlong  = params.spec_draft_n_max_xlong;
            adaptive_cache_type_k_xlong = params.cache_type_k_xlong != GGML_TYPE_COUNT
                ? params.cache_type_k_xlong : params.cache_type_k;
            adaptive_cache_type_v_xlong = params.cache_type_v_xlong != GGML_TYPE_COUNT
                ? params.cache_type_v_xlong : params.cache_type_v;
            adaptive_kvarn_xlong    = params.cache_type_k_xlong != GGML_TYPE_COUNT
                ? params.kvarn_xlong : params.kvarn;
            adaptive_cache_kvarn_bits_k_xlong = params.cache_type_k_xlong != GGML_TYPE_COUNT
                ? params.cache_kvarn_bits_k_xlong : params.cache_kvarn_bits_k;
            adaptive_cache_kvarn_bits_v_xlong = params.cache_type_v_xlong != GGML_TYPE_COUNT
                ? params.cache_kvarn_bits_v_xlong : params.cache_kvarn_bits_v;

            adaptive_batch_xxlong   = params.batch_size_xxlong > 0 ? params.batch_size_xxlong : params.n_batch;
            adaptive_ubatch_xxlong  = params.ubatch_size_xxlong > 0 ? params.ubatch_size_xxlong : params.n_ubatch;
            adaptive_draft_n_xxlong = params.spec_draft_n_max_xxlong;
            adaptive_cache_type_k_xxlong = params.cache_type_k_xxlong != GGML_TYPE_COUNT
                ? params.cache_type_k_xxlong : params.cache_type_k;
            adaptive_cache_type_v_xxlong = params.cache_type_v_xxlong != GGML_TYPE_COUNT
                ? params.cache_type_v_xxlong : params.cache_type_v;
            adaptive_kvarn_xxlong   = params.cache_type_k_xxlong != GGML_TYPE_COUNT
                ? params.kvarn_xxlong : params.kvarn;
            adaptive_cache_kvarn_bits_k_xxlong = params.cache_type_k_xxlong != GGML_TYPE_COUNT
                ? params.cache_kvarn_bits_k_xxlong : params.cache_kvarn_bits_k;
            adaptive_cache_kvarn_bits_v_xxlong = params.cache_type_v_xxlong != GGML_TYPE_COUNT
                ? params.cache_kvarn_bits_v_xxlong : params.cache_kvarn_bits_v;

            if (params.ctx_size_xxlong > 0 && params.cache_type_k_xxlong == GGML_TYPE_COUNT) {
                adaptive_cache_kvarn_bits_k_xxlong = 4;
                adaptive_cache_kvarn_bits_v_xxlong = 4;
                adaptive_cache_type_k_xxlong = GGML_TYPE_Q4_0;
                adaptive_cache_type_v_xxlong = GGML_TYPE_Q4_0;
                adaptive_kvarn_xxlong.type = llama_kvarn_type_from_name("kvarn_k4v4_g128");
            }

            adaptive_batch_xxxlong   = params.batch_size_xxxlong > 0 ? params.batch_size_xxxlong : params.n_batch;
            adaptive_ubatch_xxxlong  = params.ubatch_size_xxxlong > 0 ? params.ubatch_size_xxxlong : params.n_ubatch;
            adaptive_draft_n_xxxlong = params.spec_draft_n_max_xxxlong;
            adaptive_cache_type_k_xxxlong = params.cache_type_k_xxxlong != GGML_TYPE_COUNT
                ? params.cache_type_k_xxxlong : params.cache_type_k;
            adaptive_cache_type_v_xxxlong = params.cache_type_v_xxxlong != GGML_TYPE_COUNT
                ? params.cache_type_v_xxxlong : params.cache_type_v;
            adaptive_kvarn_xxxlong   = params.cache_type_k_xxxlong != GGML_TYPE_COUNT
                ? params.kvarn_xxxlong : params.kvarn;
            adaptive_cache_kvarn_bits_k_xxxlong = params.cache_type_k_xxxlong != GGML_TYPE_COUNT
                ? params.cache_kvarn_bits_k_xxxlong : params.cache_kvarn_bits_k;
            adaptive_cache_kvarn_bits_v_xxxlong = params.cache_type_v_xxxlong != GGML_TYPE_COUNT
                ? params.cache_kvarn_bits_v_xxxlong : params.cache_kvarn_bits_v;

            if (params.ctx_size_xxxlong > 0 && params.cache_type_k_xxxlong == GGML_TYPE_COUNT) {
                adaptive_cache_kvarn_bits_k_xxxlong = 4;
                adaptive_cache_kvarn_bits_v_xxxlong = 4;
                adaptive_cache_type_k_xxxlong = GGML_TYPE_Q4_0;
                adaptive_cache_type_v_xxxlong = GGML_TYPE_Q4_0;
                adaptive_kvarn_xxxlong.type = llama_kvarn_type_from_name("kvarn_k4v4_g128");
            }

            adaptive_spec_draft_short.type_k = params.spec_draft_type_k_short != GGML_TYPE_COUNT
                ? params.spec_draft_type_k_short : params.speculative.draft.cache_type_k;
            adaptive_spec_draft_short.type_v = params.spec_draft_type_v_short != GGML_TYPE_COUNT
                ? params.spec_draft_type_v_short : params.speculative.draft.cache_type_v;
            adaptive_spec_draft_short.bits_k = params.spec_draft_kvarn_bits_k_short;
            adaptive_spec_draft_short.bits_v = params.spec_draft_kvarn_bits_v_short;
            adaptive_spec_draft_short.kvarn = params.spec_draft_kvarn_short;

            adaptive_spec_draft_medium.type_k = params.spec_draft_type_k_medium != GGML_TYPE_COUNT
                ? params.spec_draft_type_k_medium : params.speculative.draft.cache_type_k;
            adaptive_spec_draft_medium.type_v = params.spec_draft_type_v_medium != GGML_TYPE_COUNT
                ? params.spec_draft_type_v_medium : params.speculative.draft.cache_type_v;
            adaptive_spec_draft_medium.bits_k = params.spec_draft_kvarn_bits_k_medium;
            adaptive_spec_draft_medium.bits_v = params.spec_draft_kvarn_bits_v_medium;
            adaptive_spec_draft_medium.kvarn = params.spec_draft_kvarn_medium;

            adaptive_spec_draft_long.type_k = params.spec_draft_type_k_long != GGML_TYPE_COUNT
                ? params.spec_draft_type_k_long : params.speculative.draft.cache_type_k;
            adaptive_spec_draft_long.type_v = params.spec_draft_type_v_long != GGML_TYPE_COUNT
                ? params.spec_draft_type_v_long : params.speculative.draft.cache_type_v;
            adaptive_spec_draft_long.bits_k = params.spec_draft_kvarn_bits_k_long;
            adaptive_spec_draft_long.bits_v = params.spec_draft_kvarn_bits_v_long;
            adaptive_spec_draft_long.kvarn = params.spec_draft_kvarn_long;

            adaptive_spec_draft_xlong.type_k = params.spec_draft_type_k_xlong != GGML_TYPE_COUNT
                ? params.spec_draft_type_k_xlong : params.speculative.draft.cache_type_k;
            adaptive_spec_draft_xlong.type_v = params.spec_draft_type_v_xlong != GGML_TYPE_COUNT
                ? params.spec_draft_type_v_xlong : params.speculative.draft.cache_type_v;
            adaptive_spec_draft_xlong.bits_k = params.spec_draft_kvarn_bits_k_xlong;
            adaptive_spec_draft_xlong.bits_v = params.spec_draft_kvarn_bits_v_xlong;
            adaptive_spec_draft_xlong.kvarn = params.spec_draft_kvarn_xlong;

            adaptive_spec_draft_xxlong.type_k = params.spec_draft_type_k_xxlong != GGML_TYPE_COUNT
                ? params.spec_draft_type_k_xxlong : params.speculative.draft.cache_type_k;
            adaptive_spec_draft_xxlong.type_v = params.spec_draft_type_v_xxlong != GGML_TYPE_COUNT
                ? params.spec_draft_type_v_xxlong : params.speculative.draft.cache_type_v;
            adaptive_spec_draft_xxlong.bits_k = params.spec_draft_kvarn_bits_k_xxlong;
            adaptive_spec_draft_xxlong.bits_v = params.spec_draft_kvarn_bits_v_xxlong;
            adaptive_spec_draft_xxlong.kvarn = params.spec_draft_kvarn_xxlong;

            adaptive_spec_draft_xxxlong.type_k = params.spec_draft_type_k_xxxlong != GGML_TYPE_COUNT
                ? params.spec_draft_type_k_xxxlong : params.speculative.draft.cache_type_k;
            adaptive_spec_draft_xxxlong.type_v = params.spec_draft_type_v_xxxlong != GGML_TYPE_COUNT
                ? params.spec_draft_type_v_xxxlong : params.speculative.draft.cache_type_v;
            adaptive_spec_draft_xxxlong.bits_k = params.spec_draft_kvarn_bits_k_xxxlong;
            adaptive_spec_draft_xxxlong.bits_v = params.spec_draft_kvarn_bits_v_xxxlong;
            adaptive_spec_draft_xxxlong.kvarn = params.spec_draft_kvarn_xxxlong;

            if (params.ctx_size_mtp_short > 0) {
                apply_profile_params(COMMON_CONTEXT_PROFILE_MTP_SHORT);
                active_context_profile = COMMON_CONTEXT_PROFILE_MTP_SHORT;
            } else {
                apply_profile_params(COMMON_CONTEXT_PROFILE_MTP);
                active_context_profile = COMMON_CONTEXT_PROFILE_MTP;
            }
        } else {
            active_context_profile = COMMON_CONTEXT_PROFILE_LONG;
            const auto output_limits = server_output_limits(params_base);
            params_base.n_outputs_max = output_limits.total;
            params_base.n_outputs_max_per_seq = output_limits.per_seq;
        }

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        bool has_spec = has_draft || spec_mtp;
        const bool has_spec_stage = has_spec;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (prepared_identity) {
            try {
                prepared_identity->verify_sources();
            } catch (const std::exception & error) {
                SRV_ERR("adaptive model identity changed during load: %s\n", error.what());
                destroy();
                return false;
            }
            adaptive_model_identity = std::move(prepared_identity);
        }

        vocab = llama_model_get_vocab(model_tgt);

        // A model file converted without the NextN/MTP tensors cannot drive
        // draft-mtp: the MTP context creation fails by design. Keep the server
        // loadable and say exactly why instead of refusing to load.
        if (has_spec && !has_draft && spec_mtp && llama_model_n_layer_nextn(model_tgt) == 0) {
            SRV_WRN("--spec-type draft-mtp requested, but '%s' declares no NextN/MTP block; "
                    "serving without speculative decoding (the GGUF was converted without the MTP tensors)\n",
                    params.model.path.c_str());
            auto & spec_types = params_base.speculative.types;
            spec_types.erase(std::remove(spec_types.begin(), spec_types.end(),
                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP), spec_types.end());
            // other requested spec types (e.g. ngram) may still be usable
            has_spec = has_draft || !spec_types.empty();
        }

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);
        const bool has_spec_mtp = std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const int32_t n_ctx_train = llama_model_n_ctx_train(model_tgt);
        const int32_t requested_long_ctx_effective = requested_long_ctx > 0 ? requested_long_ctx : n_ctx_train;
        // The model's post-load training context is the only valid long ceiling.
        // Reject a larger declaration instead of silently serving a smaller one.
        adaptive_long_ctx = common_context_is_adaptive(params_base)
            ? std::min(requested_long_ctx_effective, n_ctx_train)
            : n_ctx;
        params_base.ctx_size_long = adaptive_long_ctx;
        if (common_context_is_adaptive(params_base) && requested_long_ctx_effective > n_ctx_train) {
            SRV_ERR("adaptive context long size (%d) exceeds model training context (%d)\n",
                    requested_long_ctx_effective, n_ctx_train);
            destroy();
            return false;
        }
        if (common_context_is_adaptive(params_base) && adaptive_long_ctx <= 0) {
            SRV_ERR("%s", "adaptive context requires a positive long context size\n");
            return false;
        }
        // Validate the original shared options: params_base may already have
        // the low-context remote backend disabled by apply_profile_params().
        if (const std::string error = common_context_adaptive_error(params, adaptive_long_ctx); !error.empty()) {
            SRV_ERR("invalid effective adaptive context configuration: %s\n", error.c_str());
            return false;
        }
        // MTP's draft context uses the same dynamic paged block geometry as the
        // target.  The shared admission budget therefore covers both caches;
        // other speculative backends remain on the conservative path.
        elastic_paged_context = params_base.kv_paged && params_base.kv_paged_dynamic && params_base.n_parallel > 1 &&
            (!has_spec || has_spec_mtp);
        paged_admission_blocks = elastic_paged_context ? params_base.n_gpu_blocks_admission : 0;

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;

                if (params_base.speculative.shadow.enabled()) {
                    llama_context * ctx_aux = spec_init->context_aux();
                    if (ctx_aux == nullptr) {
                        SRV_ERR("%s", "failed to create shadow auxiliary context\n");
                        return false;
                    }
                    params_base.speculative.shadow.ctx_tgt = ctx_tgt;
                    params_base.speculative.shadow.ctx_dft = ctx_aux;
                }
            }

            load_progress_callback(1.0f, &load_progress_spec);
        } else if (has_spec_stage) {
            // the spec stage was announced before the model told us it has no MTP
            // block: report it complete so the load progress does not stall
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (adaptive && (is_mixed || mmproj_usage.use_non_causal)) {
                    SRV_ERR("%s", "adaptive vision requires causal image decoding across microbatches\n");
                    return false;
                }
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        int n_ctx_slot_value = llama_n_ctx_seq(ctx_tgt);
        if (elastic_paged_context) {
            n_ctx_slot_value = n_ctx;
        }
        {
            // Keep the fork's elastic paged slot size, while applying upstream's
            // per-slot cap diagnostics and limit when requested.
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;
            if (elastic_paged_context) {
                if (params_base.kv_unified_per_slot > 0) {
                    n_ctx_slot_value = std::min(n_ctx_slot_value, params_base.kv_unified_per_slot);
                }
            } else {
                n_ctx_slot_value = std::min(n_ctx_slot_value, n_ctx_capped);
            }

            if (n_ctx_slot_value > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_slot_value, n_ctx_train);
            }
        }
        if (n_ctx_slot_value > n_ctx_train) {
            n_ctx_slot_value = n_ctx_train;
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s', elastic_paged_context = %s\n",
                params_base.n_parallel, n_ctx_slot_value, params_base.kv_unified ? "true" : "false", elastic_paged_context ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        const bool migrate_mtp_only = spec != nullptr &&
                std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end() &&
                std::all_of(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                        [](common_speculative_type type) {
                            return type == COMMON_SPECULATIVE_TYPE_NONE ||
                                   type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
                        }) &&
                !params_base.speculative.shadow.enabled();
        if (params_base.remote_attn_prefill == "migrate" &&
                (params_base.n_parallel != 1 || (spec != nullptr && !migrate_mtp_only))) {
            SRV_ERR("%s", "remote-attn-prefill=migrate requires one slot and supports only standalone MTP drafting\n");
            return false;
        }

        draft_owns_state = server_draft_context_owns_state(
                ctx_dft != nullptr, common_speculative_draft_memory_is_shared(spec.get()));
        ctx_dft_seq_rm_type = draft_owns_state ?
                common_context_can_seq_rm(ctx_dft) : COMMON_CONTEXT_SEQ_RM_TYPE_NO;

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        const uint32_t initial_position_split_p = server_effective_position_split_p(params_base);
        if (server_mtp_position_split_enabled() && initial_position_split_p > 0) {
            SRV_INF("MTP position-split: target profile ctx=%d has P=%u; drafts never cross the boundary (non-speculative crossing step)\n",
                    n_ctx_slot_value, initial_position_split_p);
        }
        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.draft_owns_state = draft_owns_state;
            slot.mem.init(ctx_tgt, slot.draft_owns_state ? ctx_dft : nullptr);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot_value;
            slot.position_split_p = initial_position_split_p;
            slot.clear_context_on_release = elastic_paged_context;

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                common_speculative_shadow_end_request(spec.get(), id_slot);
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = std::max({params_base.n_batch, (int32_t) llama_n_batch(ctx_tgt), params_base.n_parallel});
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib,
                common_context_is_adaptive(params_base) && adaptive_max_ctx() > 0 ? adaptive_max_ctx() : n_ctx);
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // Propagate public defaults back to the HTTP layer, but keep the
        // adaptive ceiling visible there while params_base describes the
        // currently allocated profile.
        params = params_base;
        if (common_context_is_adaptive(params_base)) {
            params.n_ctx = adaptive_max_ctx();
            params.speculative.draft.ctx_tgt = nullptr;
            params.speculative.draft.ctx_dft = nullptr;
            params.speculative.shadow.ctx_tgt = nullptr;
            params.speculative.shadow.ctx_dft = nullptr;
        }

        // AUTO disk prompt/KV cache (invariant 1): compute the model fingerprint and build the
        // longest-prefix index ONCE, header-only - but ONLY when the feature is enabled. When OFF
        // this is a single boolean test and nothing else (no fingerprint, no scan, no allocation).
        if (params_base.slot_save_auto && !auto_cache_enabled()) {
            SRV_WRN("%s", "auto disk prompt cache disabled: adapter/control-vector content identity is unavailable\n");
        }
        if (auto_cache_enabled()) {
            cur_fp = auto_compute_fingerprint();
            auto_index_scan();
            SRV_INF("auto disk prompt cache enabled: indexed %zu prefix boundaries from %s (block=%d)\n",
                    auto_idx.by_boundary.size(), params_base.slot_save_path.c_str(), params_base.slot_save_block);
        }

        if (!is_resume) {
            const bool ok = init();
            if (ok) {
                publish_adaptive_status();
            }
            return ok;
        }

        publish_adaptive_status();
        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        if (!gpu_power.init({
                params_base.gpu_power_prefill,
                params_base.gpu_power_decode,
                params_base.gpu_mem_clock_decode,
                params_base.gpu_mem_clock_prefill,
                params_base.gpu_power_device,
                server_gpu_power_backend_from_string(params_base.gpu_power_backend),
                params_base.gpu_fabric_state,
                params_base.apu_tdp,
                params_base.amd_sclk_decode,
                params_base.amd_sclk_prefill,
                params_base.gpu_power_amd_device,
            })) {
            return false;
        }

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            if (!is_yielding) handle_shared_remote_failure();
            const bool handled = process_single_task(std::move(task), is_yielding);
            // While yielding a decode is still running; finish it before
            // invalidating slots or releasing their state.
            if (!is_yielding) handle_shared_remote_failure();
            return handled;
        });
        queue_tasks.on_update_slots([this]() {
            if (handle_shared_remote_failure()) return;
            update_slots();
            handle_shared_remote_failure();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots && prompt_cache) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    bool uses_mtp() const {
        return spec && std::find(params_base.speculative.types.begin(),
                params_base.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    int64_t get_context_reservation(const server_task & task) const {
        const int32_t n_predict = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        if (n_predict < 0) {
            return n_ctx;
        }

        return (int64_t) task.n_tokens() + n_predict;
    }

    bool has_context_reservation(const server_task & task) const {
        int64_t n_reserved = get_context_reservation(task);
        int32_t n_active = 0;

        for (const server_slot & slot : slots) {
            if (slot.is_processing()) {
                n_reserved += slot.n_ctx_reservation;
                ++n_active;
            }
        }

        if (n_reserved > n_ctx) {
            return false;
        }

        if (n_active == 0 || paged_admission_blocks == 0) {
            return true;
        }

        const uint64_t n_blocks = (n_reserved + params_base.block_size - 1) / params_base.block_size;
        return n_blocks <= paged_admission_blocks;
    }

    bool select_adaptive_context(server_task & task) {
        if (!common_context_is_adaptive(params_base)) {
            return true;
        }

        if (adaptive_context_unavailable) {
            send_error(task, "adaptive context is unavailable after a failed profile transition", ERROR_TYPE_UNAVAILABLE);
            return false;
        }

        if (task.is_parent()) {
            send_error(task, "adaptive context supports one completion per request", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        try {
            task.context_budget = common_context_budget_for_task(
                params_base, task.n_tokens(), task.params.n_predict, task.need_sampling());
        } catch (const std::exception & error) {
            send_error(task, string_format("invalid adaptive context budget: %s", error.what()), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        const int32_t max_allowed_ctx = adaptive_max_ctx();
        if (max_allowed_ctx <= 0) {
            send_error(task, "adaptive context has no positive maximum context", ERROR_TYPE_SERVER);
            return false;
        }
        if (task.context_budget.total_tokens > max_allowed_ctx) {
            send_error(
                task.id,
                string_format("request (%lld tokens plus output) exceeds the shared context size (%d tokens)",
                    (long long) task.context_budget.total_tokens, max_allowed_ctx),
                ERROR_TYPE_EXCEED_CONTEXT_SIZE,
                task.n_tokens(),
                max_allowed_ctx);
            return false;
        }

        task.context_profile = common_context_profile_for_budget(
            params_base, task.context_budget.total_tokens);
        SRV_INF("adaptive context task id = %d: %lld prompt + %lld output = %lld -> %s\n",
            task.id,
            (long long) task.context_budget.prompt_tokens,
            (long long) task.context_budget.output_reserve,
            (long long) task.context_budget.total_tokens,
            adaptive_status_profile_name((int) task.context_profile).c_str());
        return true;
    }

    bool adaptive_slots_idle() const {
        return std::none_of(slots.begin(), slots.end(), [](const server_slot & slot) {
            return slot.is_processing();
        });
    }

    void unbind_slots_from_context() {
        for (auto & slot : slots) {
            slot.ctx_tgt = nullptr;
            slot.ctx_dft = nullptr;
            slot.mem.init(nullptr, nullptr);
            slot.spec = nullptr;
            slot.n_ctx = 0;
            slot.position_split_p = 0;
            slot.bootstrap_pending = false;
        }
    }

    void enter_adaptive_unavailable() {
        spec.reset();
        spec_init.reset();
        params_base.speculative.draft.ctx_tgt = nullptr;
        params_base.speculative.draft.ctx_dft = nullptr;
        params_base.speculative.shadow.ctx_tgt = nullptr;
        params_base.speculative.shadow.ctx_dft = nullptr;
        ctx_dft = nullptr;
        model_dft = nullptr;
        if (llama_init && llama_init->context()) {
            llama_init->release_context();
        }
        ctx_tgt = nullptr;
        n_ctx = 0;
        unbind_slots_from_context();
        adaptive_context_unavailable = true;
        publish_adaptive_status();
        SRV_ERR("%s", "adaptive context is unavailable after a failed transition; rejecting inference tasks\n");
    }

    void bind_slots_to_active_context() {
        draft_owns_state = server_draft_context_owns_state(
                ctx_dft != nullptr, common_speculative_draft_memory_is_shared(spec.get()));
        if (auto_cache_enabled()) {
            cur_fp = auto_compute_fingerprint();
            auto_index_scan();
        }
        const int slot_ctx = active_n_ctx_slot();
        const uint32_t slot_position_split_p = server_effective_position_split_p(params_base);
        if (server_mtp_position_split_enabled() && slot_position_split_p > 0) {
            SRV_INF("MTP position-split: target profile ctx=%d has P=%u; drafts never cross the boundary (non-speculative crossing step)\n",
                    slot_ctx, slot_position_split_p);
        }
        for (auto & slot : slots) {
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.draft_owns_state = draft_owns_state;
            slot.mem.init(ctx_tgt, slot.draft_owns_state ? ctx_dft : nullptr);
            slot.prompt_cleanup_failed = false;
            slot.spec = spec.get();
            slot.n_ctx = slot_ctx;
            slot.position_split_p = slot_position_split_p;
            slot.bootstrap_pending = false;
            slot.clear_context_on_release = elastic_paged_context;
        }
        // The extended batch caches the context's memory pointer. Rebind even
        // when capacity is unchanged or smaller: the previous context has been
        // destroyed. This also runs when a failed transition restores the old
        // profile in a newly created context.
        batch.init(ctx_tgt, std::max({batch.n_tokens_alloc, (int32_t) llama_n_batch(ctx_tgt),
                params_base.n_parallel}), llama_model_n_embd_inp(model_tgt));
    }

    bool rebuild_active_speculation(common_context_profile profile) {
        spec.reset();
        spec_init.reset();
        params_base.speculative.draft.ctx_tgt = nullptr;
        params_base.speculative.draft.ctx_dft = nullptr;
        params_base.speculative.shadow.ctx_tgt = nullptr;
        params_base.speculative.shadow.ctx_dft = nullptr;
        ctx_dft = nullptr;
        model_dft = nullptr;

        // a file without a NextN block cannot create an MTP context; treat the
        // profile as non-speculative instead of failing the adaptive transition
        const bool use_mtp = params_base.speculative.draft.n_max > 0 &&
                llama_model_n_layer_nextn(model_tgt) > 0;
        if (!use_mtp) {
            ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
            ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
            bind_slots_to_active_context();
            return true;
        }

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            return false;
        }

        try {
            common_params params_dft = common_base_params_to_speculative(params_base);
            spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
            model_dft = spec_init->model();
            ctx_dft = spec_init->context();
            if (!ctx_dft) {
                return false;
            }
            params_base.speculative.draft.ctx_tgt = ctx_tgt;
            params_base.speculative.draft.ctx_dft = ctx_dft;

            if (params_base.speculative.shadow.enabled()) {
                llama_context * ctx_aux = spec_init->context_aux();
                if (ctx_aux == nullptr) {
                    SRV_ERR("%s", "failed to create shadow auxiliary context\n");
                    return false;
                }
                params_base.speculative.shadow.ctx_tgt = ctx_tgt;
                params_base.speculative.shadow.ctx_dft = ctx_aux;
            }

            spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            if (!spec) {
                return false;
            }
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        } catch (const std::exception & error) {
            SRV_ERR("adaptive speculative rebuild failed: %s\n", error.what());
            return false;
        }
        bind_slots_to_active_context();
        return true;
    }

    // Convert the newest compatible q4 snapshot to a private file and restore
    // it directly into the empty target context. The original RAM cache stays
    // intact until commit; no complete converted host vector is needed.
    bool adaptive_convert_cached_prompts_to_kvarn() {
        if (!prompt_cache || !ctx_tgt || ctx_dft || slots.size() != 1) {
            return false;
        }
        const std::string target_layout = common_prompt_cache_layout(ctx_tgt);
        for (auto it = prompt_cache->states.rbegin(); it != prompt_cache->states.rend(); ++it) {
            const auto & state = *it;
            if (state.quarantined || state.data.main.empty() || state.prompt.tokens.empty() ||
                    state.model != model_tgt || state.prompt.tokens.has_media() ||
                    state.model_instance != llama_model_mtp_weights_get_info(model_tgt).model_instance ||
                    state.prompt.tokens.size() > llama_n_ctx_seq(ctx_tgt) ||
                    !common_prompt_cache_layout_convertible(state.layout_tgt, target_layout) ||
                    common_prompt_cache_layout_reusable(state.layout_tgt, target_layout)) {
                continue;
            }
            try {
                if (state.digest() != state.checksum) {
                    SRV_WRN("%s", "adaptive streaming conversion: source checksum mismatch\n");
                    continue;
                }
                const auto & tokens = state.prompt.tokens.get_tokens();
                if (tokens.size() != state.prompt.tokens.size() ||
                        state.pos_tgt != (llama_pos) tokens.size() - 1) {
                    continue;
                }
                // Prefer the configured disk cache over /tmp, which may be tmpfs.
                const auto base = params_base.slot_save_path.empty()
                    ? std::filesystem::temp_directory_path()
                    : std::filesystem::path(params_base.slot_save_path);
                const auto dir = base / (".adaptive-convert-" + std::to_string(getpid()) +
                                         "-" + std::to_string(ggml_time_us()));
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
                const int64_t convert_start = ggml_time_us();
                const auto layout = common_json::parse(state.layout_tgt);
                const size_t written = llama_state_seq_convert_data_rotated(
                    ctx_tgt, state.data.main.data(), state.data.main.size(), 0,
                    tokens.data(), tokens.size(), path.c_str(),
                    restored.data(), restored.size(), &count,
                    layout.at("rotation_k").get<int32_t>(), layout.at("rotation_v").get<int32_t>());
                if (!written || count != tokens.size() || restored != tokens) {
                    SRV_WRN("%s", "adaptive streaming conversion: source rejected\n");
                    continue;
                }
                const double convert_ms = (ggml_time_us() - convert_start) / 1000.0;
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
                server_prompt candidate = state.prompt.clone();
                candidate.checkpoints.clear(); // q4 checkpoints do not match KVarN
                auto & slot = slots.front();
                const size_t loaded = llama_state_seq_load_file_streaming(
                    ctx_tgt, path.c_str(), slot.id, restored.data(), restored.size(),
                    &count, written, XXH64_digest(&hash));
                if (loaded != written || count != tokens.size() || restored != tokens ||
                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) != state.pos_tgt) {
                    if (!slot.prompt_clear()) return false;
                    SRV_WRN("%s", "adaptive streaming conversion: restore rejected\n");
                    continue;
                }
                slot.prompt = std::move(candidate);
                // The converted prefix is target-only: with an MTP destination the
                // RAM prompt-cache loader restores it (with q4->KVarN conversion) and
                // the decode re-syncs the rebuilt draft/carry via bootstrap; a direct
                // target-only load needs no pending bootstrap.
                slot.bootstrap_pending = false;
                SRV_INF("adaptive streaming conversion: restored %zu tokens, %zu bytes directly into target, convert_ms=%.3f, restore_ms=%.3f\n",
                        tokens.size(), written, convert_ms,
                        (ggml_time_us() - convert_start) / 1000.0 - convert_ms);
                return true;
            } catch (const std::exception & error) {
                if (!slots.front().prompt_clear()) return false;
                SRV_WRN("adaptive streaming conversion: %s\n", error.what());
            }
        }
        return false;
    }

    uint32_t adaptive_profile_ctx_size(common_context_profile profile) const {
        switch (profile) {
            case COMMON_CONTEXT_PROFILE_MTP_SHORT: return params_base.ctx_size_mtp_short;
            case COMMON_CONTEXT_PROFILE_MTP:       return params_base.ctx_size_mtp;
            case COMMON_CONTEXT_PROFILE_LONG:      return adaptive_long_ctx;
            case COMMON_CONTEXT_PROFILE_XLONG:     return params_base.ctx_size_xlong;
            case COMMON_CONTEXT_PROFILE_XXLONG:    return params_base.ctx_size_xxlong;
            case COMMON_CONTEXT_PROFILE_XXXLONG:   return params_base.ctx_size_xxxlong;
            default:                               return 0;
        }
    }

    // True when the profile runs the mixed CUDA KVarN + Vulkan Qx cache
    // (mirrors the remote-attention gate in apply_profile_params()).
    bool adaptive_profile_is_mixed(common_context_profile profile) const {
        const int32_t ctx = (int32_t) adaptive_profile_ctx_size(profile);
        return params_base.remote_attn_min_ctx_size > 0 && ctx > 0 &&
            !adaptive_remote_attn_host.empty() &&
            ((adaptive_remote_attn_cache_type_k != GGML_TYPE_COUNT &&
              adaptive_remote_attn_cache_type_v != GGML_TYPE_COUNT) ||
             adaptive_remote_native_companion != LLAMA_REMOTE_COMPANION_NONE) &&
            common_context_remote_attn_enabled(params_base, ctx);
    }

    static bool adaptive_layout_is_pure_kvarn(const std::string & layout) {
        try {
            const common_json parsed = common_json::parse(layout);
            return parsed.is_object() && !parsed.value("kv_layout_known", true) &&
                !parsed.value("mixed_kv", false);
        } catch (const std::exception &) {
            return false;
        }
    }

    // Longest verified prefix of `req` held by a PURE KVarN snapshot in the disk
    // store (header-only scan, independent of the layout-filtered auto index).
    size_t adaptive_pure_disk_prefix(const llama_tokens & req) const {
        size_t best = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(params_base.slot_save_path, ec), end;
             !ec && it != end; it.increment(ec)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) {
                continue;
            }
            const std::string path = it->path().string();
            const std::string base = it->path().filename().string();
            if (path.size() < 4 || path.compare(path.size() - 4, 4, ".bin") != 0 ||
                    base.find(".tmp") != std::string::npos) {
                continue;
            }
            const auto file = read_unified_snapshot(path, false);
            if (!file || file->model != adaptive_model_identity->fingerprint() ||
                    !adaptive_layout_is_pure_kvarn(file->layout)) {
                continue;
            }
            size_t prefix = 0;
            while (prefix < file->tokens.size() && prefix < req.size() &&
                    file->tokens[prefix] == req[prefix]) {
                ++prefix;
            }
            // A FULL/recurrent state cannot be partially rewound.
            if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART && prefix != file->tokens.size()) {
                continue;
            }
            best = std::max(best, prefix);
        }
        return best;
    }

    // Longest prefix of `tokens` already reachable without the disk store: a live slot or
    // any RAM prompt-cache state.
    size_t adaptive_resident_prefix(const server_tokens & tokens) const {
        size_t best = 0;
        for (const auto & slot : slots) {
            best = std::max(best, slot.prompt.tokens.get_common_prefix(tokens));
        }
        if (prompt_cache) {
            for (const auto & state : prompt_cache->states) {
                if (state.model == model_tgt) {
                    best = std::max(best, state.prompt.tokens.get_common_prefix(tokens));
                }
            }
        }
        return best;
    }

    // Restart case for the one-way PURE KVarN -> MIXED handoff. The disk store cannot
    // convert a pure snapshot into the mixed layout, and the handoff only consumes a RAM
    // prompt-cache state captured from a live pure context. When the task enters a mixed
    // profile and only the disk holds a long pure prefix, stage it: switch to the pure
    // profile that fits the snapshot, restore it from disk, and let the regular profile
    // switch publish the slot to the RAM cache and run the handoff.
    // Returns false only if a needed profile transition failed.
    bool adaptive_stage_pure_disk_prefix(const server_task & task) {
        constexpr size_t MIN_STAGE_TOKENS = 4096;
        if (!common_context_is_adaptive(params_base) || !auto_cache_enabled() || !prompt_cache ||
                !task.params.cache_prompt || !task.need_sampling() || task.is_parent() ||
                task.tokens.has_media() || !adaptive_model_identity) {
            return true;
        }
        const common_context_profile target = task.context_profile;
        if (target == active_context_profile || !adaptive_profile_is_mixed(target) ||
                !adaptive_slots_idle()) {
            return true;
        }
        const llama_tokens req = task.tokens.get_text_tokens();
        const size_t disk_prefix = adaptive_pure_disk_prefix(req);
        const size_t resident_prefix = adaptive_resident_prefix(task.tokens);
        if (disk_prefix < MIN_STAGE_TOKENS || disk_prefix < resident_prefix + MIN_STAGE_TOKENS / 4) {
            return true;
        }
        // Opt in only for a pure prefix entirely below the XXXL split.  The
        // destination's existing auto-restore path validates the snapshot and
        // imports pure KVarN into an empty overflow; a rejected import remains
        // a cache miss.  This avoids creating an intermediate local context.
        const char * direct = std::getenv("LLAMA_ADAPTIVE_DIRECT_PURE_DISK_RESTORE");
        // The active local profile disables the effective split, so consult
        // the configured boundary rather than the current context's boundary.
        const uint32_t split_p = server_direct_disk_policy::configured_split(
                params_base.kv_position_split_p, std::getenv("LLAMA_KV_POSITION_SPLIT_P"));
        if (server_direct_disk_policy::eligible(direct, target == COMMON_CONTEXT_PROFILE_XXXLONG,
                                               disk_prefix, split_p)) {
            SRV_INF("adaptive direct restore: %zu-token pure KVarN prefix within split P=%u\n",
                    disk_prefix, split_p);
            return true;
        }
        const common_context_profile stage = common_context_profile_for_budget(
                params_base, (int64_t) disk_prefix + 1);
        if (stage == target || adaptive_profile_is_mixed(stage)) {
            return true;
        }
        SRV_INF("adaptive staged restore: %zu-token pure KVarN disk prefix (resident %zu) for mixed profile %s, staging through %s\n",
                disk_prefix, resident_prefix, adaptive_status_profile_name((int) target).c_str(),
                adaptive_status_profile_name((int) stage).c_str());
        if (stage != active_context_profile && !switch_adaptive_context(stage)) {
            return false;
        }
        server_slot * slot = nullptr;
        for (auto & candidate : slots) {
            if (!candidate.is_processing() && !candidate.prompt_cleanup_failed) {
                slot = &candidate;
                break;
            }
        }
        if (slot == nullptr) {
            return true;
        }
        if (!slot->prompt.tokens.empty()) {
            slot->prompt_save(*prompt_cache);
            if (handle_native_cache_invalidation()) return false;
            prompt_cache->update();
        }
        const auto cand = auto_index_lookup(req);
        if (!cand) {
            SRV_WRN("%s", "adaptive staged restore: no indexed disk candidate under the staging profile\n");
            return true;
        }
        const int restored = auto_restore_into_slot(*slot, *cand, req, 0);
        if (slot->prompt_cleanup_failed) return false;
        SRV_INF("adaptive staged restore: restored %d tokens into profile %s\n",
                restored, adaptive_status_profile_name((int) stage).c_str());
        return true;
    }

    bool switch_adaptive_context(common_context_profile requested, const server_task * incoming = nullptr) {
        if (!common_context_is_adaptive(params_base)) {
            return true;
        }
        if (adaptive_context_unavailable) {
            return false;
        }
        // A poisoned wavefront context refuses every decode; rebuild it even
        // when the requested profile is already active.
        const bool poisoned = ctx_tgt && llama_wavefront_context_poisoned(ctx_tgt);
        const bool media = incoming && needs_media_mode(*incoming);
        const bool old_media = adaptive_media_mode;
        if (requested == active_context_profile && media == old_media && !poisoned) {
            return true;
        }
        if (poisoned) {
            SRV_WRN("%s", "adaptive context: recreating poisoned RKVA wavefront context\n");
        }
        if (!adaptive_slots_idle()) {
            return false;
        }

        const int64_t transition_start_us = ggml_time_us();
        adaptive_context_transitioning = true;
        publish_adaptive_status();
        struct transition_status_guard {
            server_context_impl * impl;
            ~transition_status_guard() {
                impl->adaptive_context_transitioning = false;
                impl->publish_adaptive_status();
            }
        } transition_guard{this};

        const common_context_profile old_profile = active_context_profile;
        common_params old_params = params_base;
        old_params.speculative.draft.ctx_tgt = nullptr;
        old_params.speculative.draft.ctx_dft = nullptr;
        old_params.speculative.shadow.ctx_tgt = nullptr;
        old_params.speculative.shadow.ctx_dft = nullptr;

        bool adopt_ahead = false;
        bool carry_ahead = false;
        if (rkva_ahead_ && rkva_ahead_->valid() && rkva_ahead_checkpoint_ && incoming &&
                !incoming->is_stateless() &&
                slots.size() == 1 && incoming->params.lora.empty() && params_base.lora_adapters.empty() &&
                params_base.control_vectors.empty() && slots.front().lora.empty() &&
                incoming->params.cache_prompt && !incoming->tokens.has_media() &&
                !slots.front().prompt.tokens.has_media() &&
                incoming->tokens.size() >= rkva_ahead_->target() &&
                slots.front().prompt.tokens.size() >= rkva_ahead_->target() &&
                rkva_ahead_checkpoint_->n_tokens == rkva_ahead_->target() &&
                rkva_ahead_owner_id_ == llama_kvarn_state_owner_id(ctx_tgt) &&
                rkva_ahead_owner_epoch_ == llama_kvarn_state_owner_epoch(ctx_tgt) &&
                rkva_ahead_checkpoint_->owner_id == llama_kvarn_state_owner_id(ctx_tgt) &&
                rkva_ahead_checkpoint_->owner_epoch == llama_kvarn_state_owner_epoch(ctx_tgt) &&
                rkva_ahead_checkpoint_->compatible_tgt(ctx_tgt) &&
                std::equal(rkva_ahead_->tokens().begin(), rkva_ahead_->tokens().end(), incoming->tokens.get_tokens().begin()) &&
                std::equal(rkva_ahead_->tokens().begin(), rkva_ahead_->tokens().end(), slots.front().prompt.tokens.get_tokens().begin())) {
            if (requested == COMMON_CONTEXT_PROFILE_XXXLONG) {
                adopt_ahead = rkva_ahead_->ready();
            } else if (!adaptive_profile_is_mixed(requested) && adaptive_draft_n_for_profile(requested) == 0 &&
                    adaptive_profile_ctx_size(requested) > params_base.kv_position_split_p &&
                    adaptive_profile_ctx_size(requested) >= rkva_ahead_->target()) {
                carry_ahead = true;
            }
            if (adopt_ahead || carry_ahead) slots.front().prompt.checkpoints.push_back(rkva_ahead_checkpoint_);
        }
        if (rkva_ahead_) llama_kvarn_ahead_capture_set(ctx_tgt, 0, nullptr, nullptr);
        if (!adopt_ahead && !carry_ahead) {
            rkva_ahead_.reset();
            rkva_ahead_checkpoint_.reset();
        }

        // Publish every reusable idle state before destroying either context.
        if (prompt_cache) {
            for (auto & slot : slots) {
                if (!slot.prompt.tokens.empty()) {
                    slot.prompt_save(*prompt_cache);
                    if (handle_native_cache_invalidation()) return false;
                }
            }
            prompt_cache->update();
        }
        for (auto & slot : slots) {
            if (!slot.prompt_clear()) {
                SRV_ERR("adaptive transition: slot %d cleanup failed\n", slot.id);
                return false;
            }
            slot.reset();
        }

        // Mixed KV handoff: record the PURE KVarN source descriptor while the
        // old context still exists.
        mixed_handoff_capture();

        const auto discard_context = [&]() {
            spec.reset();
            spec_init.reset();
            params_base.speculative.draft.ctx_tgt = nullptr;
            params_base.speculative.draft.ctx_dft = nullptr;
            params_base.speculative.shadow.ctx_tgt = nullptr;
            params_base.speculative.shadow.ctx_dft = nullptr;
            ctx_dft = nullptr;
            model_dft = nullptr;
            if (llama_init && llama_init->context()) {
                llama_init->release_context();
            }
            ctx_tgt = nullptr;
            unbind_slots_from_context();
        };

        const auto restore_old = [&]() -> bool {
            active_context_profile = old_profile;
            params_base = old_params;
            params_base.speculative.draft.ctx_tgt = nullptr;
            params_base.speculative.draft.ctx_dft = nullptr;
            params_base.speculative.shadow.ctx_tgt = nullptr;
            params_base.speculative.shadow.ctx_dft = nullptr;
            adaptive_media_mode = old_media;
            apply_profile_params(old_profile);
            const bool old_resident = params_base.speculative.draft.n_max > 0;
            if (!llama_model_mtp_weights_set_resident(model_tgt,
                    old_resident, adaptive_test_mtp_fault("rollback", old_profile, old_resident))) {
                ctx_tgt = nullptr;
                unbind_slots_from_context();
                return false;
            }
            if (adaptive_test_fault("rollback-after-residency", old_profile)) {
                SRV_WRN("%s", "adaptive test fault: rollback after MTP residency\n");
                return false;
            }
            if (!llama_init->recreate_context(params_base)) {
                ctx_tgt = nullptr;
                unbind_slots_from_context();
                return false;
            }
            ctx_tgt = llama_init->context();
            if (adaptive_test_fault("rollback-after-context", old_profile)) {
                SRV_WRN("%s", "adaptive test fault: rollback after context recreation\n");
                discard_context();
                return false;
            }
            if (ctx_tgt == nullptr || !rebuild_active_speculation(old_profile)) {
                discard_context();
                return false;
            }
            n_ctx = llama_n_ctx(ctx_tgt);
            adaptive_context_unavailable = false;
            return true;
        };

        discard_context();

        adaptive_media_mode = media;
        apply_profile_params(requested);
        if (old_media != media) {
            SRV_INF("adaptive vision: target-only media mode=%d\n", int(media));
        }
        const bool resident = params_base.speculative.draft.n_max > 0;
        const auto req_name = adaptive_status_profile_name((int) requested);
        if (!llama_model_mtp_weights_set_resident(model_tgt, resident,
                adaptive_test_mtp_fault("candidate", requested, resident))) {
            rkva_ahead_.reset();
            rkva_ahead_checkpoint_.reset();
            SRV_WRN("adaptive test fault: candidate %s MTP residency/upload\n",
                    req_name.c_str());
            SRV_ERR("adaptive context transition to %s failed; attempting rollback\n",
                    req_name.c_str());
            if (!restore_old()) {
                enter_adaptive_unavailable();
            }
            return false;
        }
        if (adaptive_test_fault("candidate-after-residency", requested)) {
            rkva_ahead_.reset();
            rkva_ahead_checkpoint_.reset();
            SRV_WRN("adaptive test fault: candidate %s after MTP residency\n",
                    req_name.c_str());
            SRV_ERR("adaptive context transition to %s failed; attempting rollback\n",
                    req_name.c_str());
            if (!restore_old()) {
                enter_adaptive_unavailable();
            }
            return false;
        }
        if (adopt_ahead && !llama_remote_attn_offer_kvarn_stage(rkva_ahead_->stage())) {
            adopt_ahead = false;
            rkva_ahead_.reset();
            rkva_ahead_checkpoint_.reset();
        }
        const bool saved_warmup = params_base.warmup;
        if (adopt_ahead) params_base.warmup = false; // warmup clears the already-populated peer
        const bool created = llama_init->recreate_context(params_base);
        params_base.warmup = saved_warmup;
        llama_remote_attn_clear_kvarn_stage_offer();
        if (!created) {
            rkva_ahead_.reset();
            rkva_ahead_checkpoint_.reset();
            SRV_ERR("adaptive context transition to %s failed; attempting rollback\n",
                    req_name.c_str());
            if (!restore_old()) {
                enter_adaptive_unavailable();
            }
            return false;
        }
        ctx_tgt = llama_init->context();
        if (ctx_tgt == nullptr || !rebuild_active_speculation(requested)) {
            SRV_ERR("%s", "adaptive context transition built an unusable speculative profile; attempting rollback\n");
            discard_context();
            rkva_ahead_.reset();
            rkva_ahead_checkpoint_.reset();
            if (!restore_old()) {
                enter_adaptive_unavailable();
            }
            return false;
        }
        if (carry_ahead) {
            if (rkva_ahead_same_kvarn(ctx_tgt->get_cparams().kvarn, adaptive_kvarn_xxxlong) &&
                    rkva_ahead_has_cuda_headroom()) {
                llama_kvarn_ahead_capture_set(ctx_tgt, params_base.kv_position_split_p,
                        server_rkva_ahead::capture, rkva_ahead_.get());
                SRV_INF("RKVA ahead: preserving staged prefix across local tier transition (%u tokens)\n",
                        rkva_ahead_->target());
            } else {
                rkva_ahead_.reset();
                rkva_ahead_checkpoint_.reset();
            }
        }
        active_context_profile = requested;
        rkva_ahead_adopted_ = adopt_ahead &&
                ggml_backend_remote_attn_kvarn_stage_taken(rkva_ahead_->stage());
        adaptive_context_unavailable = false;
        n_ctx = llama_n_ctx(ctx_tgt);
        const bool source_is_q4 = old_params.cache_kvarn_bits_k == 0 &&
            old_params.cache_kvarn_bits_v == 0 &&
            old_params.cache_type_k == GGML_TYPE_Q4_0 &&
            old_params.cache_type_v == GGML_TYPE_Q4_0;
        const bool destination_is_kvarn = params_base.cache_kvarn_bits_k > 0 &&
            params_base.cache_kvarn_bits_v > 0;
        if (prompt_cache && source_is_q4 && destination_is_kvarn) {
            const int64_t conversion_start_us = ggml_time_us();
            const bool converted = adaptive_convert_cached_prompts_to_kvarn();
            SRV_INF("adaptive context KVarN conversion: %s, conversion_ms=%.3f\n",
                    converted ? "completed" : "no cached state converted",
                    (ggml_time_us() - conversion_start_us) / 1000.0);
        }
        const auto mtp_info = llama_model_mtp_weights_get_info(model_tgt);
        SRV_INF("adaptive context transition complete: %s, n_ctx=%d, transition_ms=%.3f, MTP_GPU=%zu, MTP_HOST=%zu, MTP_ALLOC=%zu, model_instance=%" PRIu64
                ", model_loads=%" PRIu64 ", main_gpu_upload_bytes=%" PRIu64
                ", mtp_gpu_upload_bytes=%" PRIu64 ", mtp_reloads=%" PRIu64 "\n",
                adaptive_status_profile_name((int) requested).c_str(), n_ctx,
                (ggml_time_us() - transition_start_us) / 1000.0,
                mtp_info.gpu_allocated_bytes, mtp_info.host_bytes, mtp_info.allocated_bytes,
                mtp_info.model_instance, mtp_info.model_load_count, mtp_info.main_gpu_upload_bytes,
                mtp_info.mtp_gpu_upload_bytes, mtp_info.mtp_reloads);
        return true;
    }

    bool clear_cache_slot(server_slot & slot) {
        if (slot.prompt_clear()) return true;
        handle_shared_remote_failure();
        return false;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            res.push_back({ slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt,
                    slot.ctx_tgt, slot.draft_owns_state ? slot.ctx_dft : nullptr,
                    prompt_reuse_alignment(), prompt_cache && prompt_cache->n_tokens() > 0,
                    slot.prompt_cleanup_failed });
        }
        return res;
    }

    // Save idle slots to RAM before releasing their unified KV cells.
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots || !prompt_cache) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                // Auto-save (write path, invariant 5): persist this slot's KV to disk
                // BEFORE the in-memory cache drops it. This runs at task-launch time for
                // idle slots (off the launching task's generation hot path), reusing the
                // exact SLOT_SAVE machinery. Gate the CALL SITE so the entire call frame
                // is elided when OFF (this is the dominant idle-slot-flush path under
                // cache_idle_slots=true). The callee keeps its own first-statement gate
                // as defense-in-depth.
                if (auto_cache_enabled()) {
                    auto_save_slot_if_useful(slot);
                }
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                const bool saved = slot.prompt_save(*prompt_cache);
                if (handle_native_cache_invalidation()) break;
                if (saved) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                // A unified sequence may be cleared only after its complete
                // target/draft state was durably admitted to the RAM cache.
                // KVarN deliberately rejects a per-sequence snapshot while
                // another logical sequence owns the shared stream.
                if (params_base.kv_unified && saved) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    const bool cleared = slot.prompt_clear();
                    if (!server_native_ram_idle_clear_safe(cleared,
                            [&] { return llama_remote_attn_backend_failed(ctx_tgt); },
                            [&] {
                                prompt_cache->native_context_invalidated = true;
                                handle_native_cache_invalidation();
                            })) break;
                }
            }
        }
    }

    // Call only when the task is sure to launch on this slot.
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        if (!prompt_cache || task.type != SERVER_TASK_TYPE_COMPLETION ||
                task.is_stateless() || !task.params.cache_prompt) {
            return;
        }
        SRV_TRC("%s", "updating prompt cache\n");
        const auto lora = get_task_lora(task);
        const uint32_t rollback_limit = uses_mtp() ? 0 : UINT32_MAX;
        const int32_t reuse_alignment = prompt_reuse_alignment();
        const int64_t t_start = ggml_time_us();
        int64_t t_phase = t_start;
        const auto * admitted = slot.prompt_save(*prompt_cache);
        if (handle_native_cache_invalidation()) return;
        slot.stats.cache_ram_save_ms = (ggml_time_us() - t_phase) / 1000.0;

        t_phase = ggml_time_us();
        auto cache_result = slot.prompt_load_result(
                *prompt_cache, task.tokens, admitted, reuse_alignment, rollback_limit, &lora);
        if (handle_native_cache_invalidation()) return;

        // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
        // the cache entry is kept on failure, so free those slots and retry once
        if (cache_result == server_prompt_cache_result::miss &&
                params_base.kv_unified && params_base.cache_idle_slots) {
            if (!clear_cache_slot(slot)) return;
            cache_idle_slots(slot.id);
            SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");
            cache_result = slot.prompt_load_result(
                    *prompt_cache, task.tokens, nullptr, reuse_alignment, rollback_limit, &lora);
            if (handle_native_cache_invalidation()) return;
        }

        if (cache_result == server_prompt_cache_result::hit && rkva_ahead_ &&
                rkva_ahead_->valid() && rkva_ahead_checkpoint_ &&
                rkva_ahead_checkpoint_->owner_id == rkva_ahead_owner_id_ &&
                rkva_ahead_checkpoint_->owner_epoch == rkva_ahead_owner_epoch_ &&
                !slot.prompt.tokens.has_media() && !task.tokens.has_media() &&
                slot.prompt.tokens.size() >= rkva_ahead_->target() &&
                task.tokens.size() >= rkva_ahead_->target() &&
                llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), slot.id) >=
                        (llama_pos) rkva_ahead_->target() - 1 &&
                std::find(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(),
                        rkva_ahead_checkpoint_) != slot.prompt.checkpoints.end() &&
                std::equal(rkva_ahead_->tokens().begin(), rkva_ahead_->tokens().end(),
                        slot.prompt.tokens.get_tokens().begin()) &&
                std::equal(rkva_ahead_->tokens().begin(), rkva_ahead_->tokens().end(),
                        task.tokens.get_tokens().begin())) {
            adopt_checkpoint_owner(slot.ctx_tgt, slot.id, slot.position_split_p > 0, true, *rkva_ahead_checkpoint_, "ahead restored prefix");
            const llama_pos target = llama_pos(rkva_ahead_->target());
            if (llama_kvarn_state_owner_id(slot.ctx_tgt) != rkva_ahead_owner_id_ ||
                    llama_kvarn_state_owner_epoch(slot.ctx_tgt) != rkva_ahead_owner_epoch_ ||
                    !restore_checkpoint_transaction(slot, *rkva_ahead_checkpoint_, slot.ctx_tgt,
                            nullptr, true, false, false) ||
                    !slot.mem.seq_rm(slot.id, target, -1)) {
                rkva_ahead_->invalidate();
                if (!clear_cache_slot(slot)) return;
                cache_result = server_prompt_cache_result::unchanged;
                SRV_WRN("%s", "RKVA ahead checkpoint restore failed; clearing the local prefix\n");
            } else {
                slot.prompt.tokens.keep_first(size_t(target));
                slot.just_restored = true;
                SRV_INF("RKVA ahead: restored local checkpoint at %d tokens\n", target);
            }
        }
        if (mixed_handoff_source_.valid &&
                (cache_result == server_prompt_cache_result::miss ||
                 (cache_result == server_prompt_cache_result::unchanged && slot.prompt.tokens.empty()))) {
            // A rejected cache entry leaves no reusable slot state.
            // Handoff installs only into an empty private candidate.
            if (!clear_cache_slot(slot)) return;
            // One-way PURE KVarN -> MIXED handoff: the prompt-cache
            // load rejected the pure snapshot for the mixed target;
            // attempt bounded prefix reuse before the cold path.
            const auto mtp_info = llama_model_mtp_weights_get_info(model_tgt);
            std::vector<const server_prompt_cache_state *> pure_candidates;
            for (const auto & state : prompt_cache->states) {
                bool pure = false;
                try {
                    const common_json layout = common_json::parse(state.layout_tgt);
                    pure = layout.is_object() &&
                            !layout.value("kv_layout_known", true) &&
                            !layout.value("mixed_kv", false);
                } catch (const std::exception &) {
                    pure = false;
                }
                if (pure && state.model == model_tgt &&
                        state.model_instance == mtp_info.model_instance &&
                        !state.prompt.tokens.empty()) {
                    pure_candidates.push_back(&state);
                }
            }
            std::sort(pure_candidates.begin(), pure_candidates.end(),
                    [&](const server_prompt_cache_state * x,
                        const server_prompt_cache_state * y) {
                        return x->prompt.tokens.get_common_prefix(task.tokens) >
                            y->prompt.tokens.get_common_prefix(task.tokens);
                    });
            bool handoff_attempted = false;
            for (const auto * state : pure_candidates) {
                if (state->prompt.tokens.get_common_prefix(task.tokens) == 0) {
                    break;
                }
                server_mixed_kv_handoff::input hi;
                hi.ctx_tgt = slot.ctx_tgt;
                hi.ctx_dft = slot.ctx_dft;
                hi.spec = slot.spec;
                hi.model = model_tgt;
                hi.seq_id = slot.id;
                hi.has_mtmd = slot.mctx != nullptr;
                hi.source = &mixed_handoff_source_;
                hi.state = state;
                hi.tokens_new = &task.tokens;
                const auto hres = server_mixed_kv_handoff::try_handoff(hi);
                handoff_attempted = true;
                if (hres.committed) {
                    slot.prompt.tokens = server_tokens(hres.prefix_tokens,
                            slot.mctx != nullptr);
                    slot.prompt.checkpoints.clear();
                    slot.bootstrap_pending = hres.mtp_bootstrap &&
                            slot.can_speculate();
                    slot.just_restored = true;
                    slot.prompt_cache_source = "mixed_handoff";
                    slot.prompt_cache_reason = hres.mtp_bootstrap
                            ? "handoff_prefix_bootstrap" : "handoff_prefix";
                    SRV_INF("%s\n", hres.marker.c_str());
                    break;
                }
                SRV_WRN("mixed KV handoff candidate rejected: %s\n",
                        hres.reason.c_str());
            }
            if (!handoff_attempted) {
                SRV_INF("%s\n", llama_kv_handoff::handoff_marker_no_source().c_str());
            }
        } else if (cache_result == server_prompt_cache_result::needs_bootstrap) {
            slot.bootstrap_pending = true;
            slot.just_restored = true;
            slot.prompt_cache_source = "ram";
            SLT_INF(slot, "%s", "target-only cache hit requires MTP bootstrap suffix\n");
        } else if (cache_result == server_prompt_cache_result::hit) {
            slot.just_restored = true;
            slot.prompt_cache_source = "ram";
        } else if (cache_result != server_prompt_cache_result::unchanged) {
            if (!clear_cache_slot(slot)) return;
        }
        slot.stats.cache_ram_load_ms = (ggml_time_us() - t_phase) / 1000.0;

        t_phase = ggml_time_us();
        prompt_cache->update();
        slot.stats.cache_ram_update_ms = (ggml_time_us() - t_phase) / 1000.0;
        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                res = slot.prompt_clear();

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        struct bootstrap_guard {
            server_slot & slot;
            bool committed = false;
            ~bootstrap_guard() {
                if (!committed) {
                    slot.bootstrap_pending = false;
                }
            }
        } bootstrap_state{slot};

        // A new task is being assigned to this slot: its prompt may differ from whatever produced
        // the slot's current `logits_last` (even at the same token count). Invalidate the capture so
        // a SLOT_SAVE issued on the new prompt can never serialize a stale, mismatched distribution.
        // The stamp is re-established only by a real decode of the new prompt (the capture point).
        slot.logits_last.clear();
        slot.logits_last_n_tokens = -1;

        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            if (!slot.prompt_clear()) {
                send_error(task, "failed to clear slot memory", ERROR_TYPE_SERVER);
                return false;
            }
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        slot.loop_guard.configure(task.params.reasoning_loop_guard);

        slot.p_min = adaptive_p_min_for_profile(active_context_profile);

        const bool task_uses_dflash = std::find(
                task.params.speculative.types.begin(),
                task.params.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != task.params.speculative.types.end();
        const bool task_uses_draft_mtp = std::find(
                task.params.speculative.types.begin(),
                task.params.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != task.params.speculative.types.end();
        const bool task_uses_adaptive_spec = task_uses_dflash || task_uses_draft_mtp;
        if (slot.can_speculate() && task_uses_adaptive_spec) {
            if (common_speculative_adaptive_dm_supported(slot.spec)) {
                common_params_speculative effective_spec = params_base.speculative;
                effective_spec.dm_controller = task.params.speculative.dm_controller;
                effective_spec.dm_profit_min = task.params.speculative.dm_profit_min;
                effective_spec.dm_profit_raise_margin = task.params.speculative.dm_profit_raise_margin;
                effective_spec.dm_profit_lower_margin = task.params.speculative.dm_profit_lower_margin;
                effective_spec.dm_profit_ewma_alpha = task.params.speculative.dm_profit_ewma_alpha;
                effective_spec.dm_profit_min_samples = task.params.speculative.dm_profit_min_samples;
                effective_spec.dm_profit_warmup = task.params.speculative.dm_profit_warmup;
                effective_spec.dm_profit_baseline_interval = task.params.speculative.dm_profit_baseline_interval;
                if (slot.p_min >= 0.0f) {
                    effective_spec.draft.p_min = slot.p_min;
                }

                slot.adaptive_dm.configure(effective_spec);
                const int base_n_max = std::min(
                        common_speculative_n_max(&effective_spec), common_speculative_n_max(slot.spec));
                slot.adaptive_dm.reset_profit_if_config_changed(
                        effective_spec, base_n_max, slot.prompt.n_tokens(), &task.params.sampling);
                const int previous_tokens = slot.task_prev ? slot.task_prev->n_tokens() : 0;
                const int current_tokens = task.n_tokens();
                const int common_tokens = previous_tokens > 0 && current_tokens > 0
                    ? slot.task_prev->tokens.get_common_prefix(task.tokens) : 0;
                const bool continuation = common_tokens > 0 && server_adaptive_dm_should_preserve_for_continuation(
                        (float) common_tokens / current_tokens, (float) common_tokens / previous_tokens);
                slot.adaptive_dm.reset_request_state(continuation);
                if (slot.adaptive_dm.dm_adaptive) {
                    if (slot.adaptive_dm.adaptive_n_max < 0) {
                        slot.adaptive_dm.apply_profit_recommendation(
                                slot.adaptive_dm.starting_profit_depth(base_n_max));
                    }
                } else {
                    slot.adaptive_dm.adaptive_n_max = -1;
                }
            } else {
                slot.adaptive_dm.adaptive_n_max = -1;
            }
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        if (params_base.kv_paged && params_base.kv_paged_dynamic) {
            int64_t request_tokens = task.n_tokens();
            if (slot.n_predict_max > 0) {
                request_tokens += slot.n_predict_max;
            }

            // The paged pool budget is n_ctx: prompt + predicted output must
            // fit or the KV growth would OOM mid-prefill and abort the whole
            // process (ggml_abort on CUDA alloc failure). Fail cleanly with a
            // context error so the client can compact instead of crash-looping.
            if (request_tokens > n_ctx) {
                slot.n_kv_reservation = 0;
                send_error(
                    task.id,
                    string_format("request (%lld tokens) exceeds the available context size (%d tokens), compact the context and retry",
                        (long long) request_tokens, n_ctx),
                    ERROR_TYPE_EXCEED_CONTEXT_SIZE,
                    (int32_t) task.n_tokens(),
                    n_ctx);
                return false;
            }

            slot.n_kv_reservation = std::min<int64_t>(request_tokens, n_ctx);

            int64_t total_tokens = slot.n_kv_reservation;
            for (const server_slot & active_slot : slots) {
                if (&active_slot != &slot && active_slot.is_processing()) {
                    total_tokens += active_slot.n_kv_reservation;
                }
            }
            total_tokens = std::min<int64_t>(total_tokens, n_ctx);

            SLT_INF(slot, "reserving paged KV for %lld tokens\n", (long long) total_tokens);
            if (!llama_memory_reserve(llama_get_memory(ctx_tgt), (uint32_t) total_tokens)) {
                send_error(task, "Failed to reserve paged KV cache.", ERROR_TYPE_SERVER);
                slot.n_kv_reservation = 0;
                return false;
            }
        }

        slot.n_ctx_reservation = elastic_paged_context ? get_context_reservation(task) : 0;

        slot.task = std::make_unique<const server_task>(std::move(task));
        slot.p_min = adaptive_p_min_for_profile(active_context_profile);
        common_speculative_shadow_new_request(spec.get(), slot.id, slot.task->id);
        if (dflash_shadow_trace_enabled()) {
            dflash_shadow_trace({{"event", "begin"}, {"request", slot.task->id}, {"slot", slot.id},
                {"temperature", slot.task->params.sampling.temp}});
        }

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child() && !(slot.position_split_p > 0 && llama_n_seq_max(ctx_tgt) > 1)
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, mtmd_audio_stream_params_default()));
            if (!slot.audio_stream) {
                send_error(slot, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            if (!slot.prompt_clear()) {
                send_error(slot, "failed to clear slot memory", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        bootstrap_state.committed = true;
        return true;
    }

    bool loop_guard_accept_enabled(const server_slot & slot) const {
        return slot.task &&
               slot.smpl &&
               slot.task->params.sampling.reasoning_budget_tracking;
    }

    bool handle_loop_guard_accept(server_slot & slot, const common_sampler_accept_info & info) {
        if (!loop_guard_accept_enabled(slot) || !info.is_generated) {
            return true;
        }

        const bool in_reasoning = server_accept_info_is_reasoning(info);
        const auto region = in_reasoning ? SERVER_LOOP_REGION_REASONING : SERVER_LOOP_REGION_VISIBLE;

        if (in_reasoning) {
            slot.reasoning_output_tokens++;
        } else {
            slot.visible_output_tokens++;
        }

        // Accounting must remain active even when loop detection is disabled.
        if (slot.task->params.reasoning_loop_guard.mode == COMMON_REASONING_LOOP_GUARD_OFF) {
            return true;
        }

        const bool forcing_reasoning_end = in_reasoning &&
                (info.reasoning_state_before == REASONING_BUDGET_FORCING ||
                 info.reasoning_state_after  == REASONING_BUDGET_FORCING);

        slot.loop_guard.accept(info.token, region);

        const bool token_is_eog = llama_vocab_is_eog(vocab, info.token);
        if (!slot.loop_guard.should_check(region, token_is_eog, forcing_reasoning_end)) {
            return true;
        }

        const auto check = slot.loop_guard.check(region);
        if (!check.triggered) {
            return true;
        }

        auto & event = slot.loop_guard_event;
        event.triggered = true;
        event.region = server_loop_guard_region_name(region);
        event.detector = check.kind;
        event.period = check.period;
        event.coverage = check.coverage;
        event.score = check.score;
        event.decoded_token_index = slot.reasoning_output_tokens + slot.visible_output_tokens;
        event.token = info.token;
        event.token_piece = check.period == 1 ? common_token_to_piece(slot.ctx_tgt, info.token, true) : "";
        event.reason = server_loop_guard_reason_to_string(check);

        const auto & params = slot.task->params.reasoning_loop_guard;
        if (region == SERVER_LOOP_REGION_REASONING &&
                params.mode == COMMON_REASONING_LOOP_GUARD_FORCE_CLOSE &&
                slot.loop_guard_interventions < params.interventions_max &&
                common_sampler_force_reasoning_end(slot.smpl.get(), /* include_message = */ false)) {
            slot.loop_guard_interventions++;
            event.interventions = slot.loop_guard_interventions;
            event.action = "force-close";
            SLT_WRN(slot,
                    "loop guard force-closing hidden reasoning at token %d (interventions=%d token=%d piece='%s'): %s\n",
                    event.decoded_token_index, event.interventions, event.token, event.token_piece.c_str(),
                    event.reason.c_str());
            return false;
        }

        event.interventions = slot.loop_guard_interventions;
        event.action = "stop";
        slot.stop = STOP_TYPE_LIMIT;
        slot.stop_detail = "reasoning_loop_guard";
        slot.has_next_token = false;
        SLT_WRN(slot,
                "loop guard stopping %s output at token %d (interventions=%d token=%d piece='%s'): %s\n",
                event.region.c_str(), event.decoded_token_index, event.interventions, event.token,
                event.token_piece.c_str(), event.reason.c_str());
        return false;
    }

    common_sampler_accept_callback make_loop_guard_accept_callback(server_slot & slot) {
        if (!loop_guard_accept_enabled(slot)) {
            return {};
        }

        return [this, &slot](const common_sampler_accept_info & info) {
            return handle_loop_guard_accept(slot, info);
        };
    }

    void observe_adaptive_profit_cycle(server_slot & slot, int accepted, int output_tokens, float verify_ms, int64_t now) {
        if (slot.adaptive_cycle_start_us == 0) {
            return;
        }

        const float cycle_ms = std::max(0.001f, (float) (now - slot.adaptive_cycle_start_us) / 1000.0f);
        slot.adaptive_cycle_start_us = 0;
        const int previous_n_max = slot.adaptive_dm.adaptive_n_max;
        const int recommended_n_max = slot.adaptive_dm.complete_profit_cycle(
                slot.get_adaptive_base_n_max(), slot.adaptive_requested_n_max, slot.adaptive_drafted_n, accepted,
                output_tokens, slot.adaptive_draft_ms, verify_ms, cycle_ms);
        if (recommended_n_max < 0) {
            return;
        }
        slot.adaptive_dm.apply_profit_recommendation(recommended_n_max);

        if (slot.adaptive_dm.adaptive_n_max != previous_n_max) {
            SLT_INF(slot, "adaptive draft-max profit: %d -> %d (score=%.2f)\n",
                    previous_n_max,
                    slot.adaptive_dm.adaptive_n_max,
                    (double) slot.adaptive_dm.profit_current_score);
        }
    }

    bool process_token(completion_token_output & result, server_slot & slot, bool is_last_in_batch = true) {
        const bool stopped_before_process = slot.stop != STOP_TYPE_NONE && !slot.has_next_token;

        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = !stopped_before_process;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete && !stopped_before_process) {
            slot.has_next_token = true;
        }

        // check the limits first: if budget is fulfilled, generation completed successfully!
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.stop_detail    = "token_limit";
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        // if context shifting is disabled, check if context capacity is reached for subsequent decoding
        if (is_last_in_batch && slot.has_next_token && !params_base.ctx_shift && slot.prompt.n_tokens() >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.stop_detail    = "context_limit";
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.stop_detail    = "indentation_limit";
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.stop_detail    = "time_limit";
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.stop_detail    = "eos";
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    // Terminal refusal: exactly one error result, then release. Never call
    // release() on a refusal path without sending the terminal error first, or
    // the client waits forever for a response.
    void fail_slot(server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot, error, type);
        slot.release();
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens >= 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.get_stats();
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.get_stats();
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->stop_detail           = slot.stop_detail;
        res->reasoning_output_tokens = slot.reasoning_output_tokens;
        res->visible_output_tokens   = slot.visible_output_tokens;
        res->loop_guard_event        = slot.loop_guard_event;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // KVarN publishes and restores only complete descriptor groups. Standard
    // and recurrent caches keep the upstream scheduling cadence.
    int32_t prompt_reuse_alignment() const {
        const int32_t kvarn_group = params_base.kvarn.type != LLAMA_KVARN_TYPE_DISABLED ?
                params_base.kvarn.group : 0;
        GGML_ASSERT(kvarn_group >= 0);
        return server_prompt_reuse_alignment(kvarn_group);
    }

    bool prompt_reuse_boundary_is_stable(int64_t n_tokens) const {
        const int32_t alignment = prompt_reuse_alignment();
        return n_tokens >= 0 && n_tokens%alignment == 0;
    }

    size_t prompt_live_native_restorable(
            const server_slot & slot,
            const server_tokens & requested) const {
        return server_prompt_live_native_restorable(slot.prompt, requested,
                slot.ctx_tgt, slot.draft_owns_state ? slot.ctx_dft : nullptr, slot.id);
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }
            if (handle_native_cache_invalidation()) {
                send_error(parent_task, "native RAM cache invalidated the context", ERROR_TYPE_SERVER);
                return false;
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

// n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        if (server_prefix_checkpoint_policy::skip_single_native_prefill(
                llama_n_seq_max(ctx_tgt), ctx_tgt->get_cparams().kv_position_split_p,
                ctx_tgt->get_cparams().remote_attn_position_split,
                ctx_tgt->get_cparams().remote_attn_native_companion != LLAMA_REMOTE_COMPANION_NONE,
                n_tokens_cur)) {
            return;
        }
        const int id_task = slot.task ? slot.task->id : -1;

        const int64_t n_tokens_checkpoint = slot.prompt.n_tokens() - n_tokens_cur;
        if (uses_mtp() && std::any_of(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(),
                [&](const auto & cur) {
                    return cur->n_tokens == n_tokens_checkpoint && cur->pos_min == pos_min && cur->pos_max == pos_max;
                })) {
            return; // this prefix's state was already captured before its suffix was replayed
        }
        if (!prompt_reuse_boundary_is_stable(n_tokens_checkpoint)) {
            SLT_TRC(slot,
                    "skipping non-descriptor KVarN checkpoint boundary (n_tokens = %" PRId64 ", alignment = %d)\n",
                    n_tokens_checkpoint, prompt_reuse_alignment());
            return;
        }

        auto checkpoint = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *checkpoint;

        cur.id_task = id_task;
        // [TAG_SLOT_SAVE_CHECKPOINTS] Stamp the mixed-KVarN lineage epoch at the
        // instant the payload is captured; the epoch can advance between the
        // checkpoint creation and a later SLOT_SAVE, so the per-checkpoint value
        // is the only one a future replay must adopt.
        cur.owner_epoch = llama_kvarn_state_owner_epoch_seq(ctx_tgt, slot.id);
        cur.owner_id    = llama_kvarn_state_owner_id_seq(ctx_tgt, slot.id);

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        const int64_t t_write_start = ggml_time_us();
        constexpr llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        const auto target = cur.update_tgt(ctx_tgt, slot.id, flags);
        const auto draft = cur.update_dft(slot.draft_owns_state ? ctx_dft : nullptr, slot.id, flags);
        if (!target.ok() || !draft.ok() || cur.empty()) {
            SLT_WRN(slot,
                    "rejected context checkpoint (target_status = %d, draft_status = %d, target_bytes = %zu, draft_bytes = %zu)\n",
                    int(target.status), int(draft.status), target.bytes, draft.bytes);
            return;
        }
        // stash the draft's speculative state with the checkpoint
        cur.update_spec(spec.get(), slot.id);

        SLT_TRC(slot, "serialized context checkpoint: target_bytes = %zu, draft_bytes = %zu, spec_bytes = %zu, write_ms = %.3f\n",
                target.bytes, draft.bytes, cur.data_spec.size(), (ggml_time_us() - t_write_start) / 1000.0);

        // Do not discard an existing checkpoint until its replacement is complete.
        // Replace only an exact boundary. Nearby checkpoints can straddle a
        // later edit, so collapsing them after every request recreates the
        // deep historical fallback this checkpoint set is meant to prevent.
        for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
            if ((*it)->n_tokens == n_tokens_checkpoint) {
                SLT_TRC(slot, "replacing context checkpoint at the same boundary (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        (*it)->pos_min, (*it)->pos_max, (*it)->n_tokens, (float) (*it)->size() / 1024 / 1024);
                it = slot.prompt.checkpoints.erase(it);
            } else {
                ++it;
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            const auto & old = *slot.prompt.checkpoints.front();
            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    old.pos_min, old.pos_max, old.n_tokens, (float) old.size() / 1024 / 1024);
            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        if (rkva_ahead_ && rkva_ahead_->valid() && slot.id == 0 &&
                n_tokens_checkpoint == rkva_ahead_->target() &&
                pos_max == n_tokens_checkpoint - 1 && !slot.prompt.tokens.has_media() &&
                slot.prompt.tokens.size() >= rkva_ahead_->target() &&
                std::equal(rkva_ahead_->tokens().begin(), rkva_ahead_->tokens().end(),
                        slot.prompt.tokens.get_tokens().begin())) {
            rkva_ahead_checkpoint_ = checkpoint;
        }
        slot.prompt.checkpoints.push_back(std::move(checkpoint));
        const auto & admitted = *slot.prompt.checkpoints.back();

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    bool restore_checkpoint_transaction(
            server_slot & slot,
            const common_prompt_checkpoint & checkpoint,
            llama_context * target,
            llama_context * draft,
            bool restore_target,
            bool restore_draft,
            bool restore_speculative) {
        const int64_t t_start = ggml_time_us();
        server_prompt_restore_timings restore_timings;
        const auto result = server_prompt_restore_transaction_diagnostic(
                target, draft, spec.get(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY,
                { checkpoint.data_tgt.data(), checkpoint.data_tgt.size() },
                { checkpoint.data_dft.data(), checkpoint.data_dft.size() },
                { checkpoint.data_spec.data(), checkpoint.data_spec.size() },
                restore_target, restore_draft, restore_speculative, &restore_timings);
        slot.stats.cache_checkpoint_restore_ms += (ggml_time_us() - t_start) / 1000.0;
        slot.stats.cache_checkpoint_prepare_ms += restore_timings.prepare_us / 1000.0;
        slot.stats.cache_checkpoint_commit_ms += restore_timings.commit_us / 1000.0;
        if (!result.success) {
            const char * component = !result.has_component ? "none" :
                    result.component == SERVER_PROMPT_STATE_MAIN ? "target" :
                    result.component == SERVER_PROMPT_STATE_DRAFT ? "draft" : "speculative";
            const char * reason = result.reason == SERVER_PROMPT_RESTORE_INVALID_IO ? "invalid transaction callbacks" :
                    result.reason == SERVER_PROMPT_RESTORE_MISSING_REQUIRED_STATE ? "missing required state" :
                    result.reason == SERVER_PROMPT_RESTORE_PREPARE_REJECTED ? "prepare rejected state" : "unknown";
            SLT_WRN(slot,
                    "checkpoint restore preparation failed (component = %s, reason = %s); destination is unchanged\n",
                    component, reason);
        }
        return result.success;
    }

    bool native_stream_eligible(const server_task & task, const server_slot & slot, bool save,
            std::string & error, bool automatic = false) const {
        if (!ctx_tgt) {
            error = "native streaming target context is unavailable";
            return false;
        }
        server_native_slot::Eligibility e;
        e.native_stream = automatic || task.slot_action.native_stream;
        e.adaptive = common_context_is_adaptive(params_base);
        e.profile_xxxl = active_context_profile == COMMON_CONTEXT_PROFILE_XXXLONG;
        e.nonadaptive_multislot = !automatic && !e.adaptive && task.slot_action.native_stream &&
                slot.position_split_p > 0 && llama_n_seq_max(ctx_tgt) > 1 &&
                llama_remote_native_kvarn_enabled(ctx_tgt);
        e.one_sequence = llama_n_seq_max(ctx_tgt) == 1 || e.nonadaptive_multislot;
        e.snapshot_supported = llama_remote_native_kvarn_snapshot_supported(ctx_tgt);
        e.native_active = llama_remote_native_kvarn_transient_active_seq(ctx_tgt, slot.id);
        e.draft_present = ctx_dft != nullptr;
        e.can_speculate = slot.can_speculate();
        e.incompatible_route_flags = task.slot_action.route_state_transfer ||
                task.slot_action.route_target_no_mtp || task.slot_action.route_state_reuse;
        e.slot_empty = slot.prompt.tokens.empty() && slot.prompt.checkpoints.empty() &&
                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) < 0;
        e.all_sequences_empty = e.slot_empty;
        if (!e.nonadaptive_multislot) {
            for (uint32_t seq = 0; seq < llama_n_seq_max(ctx_tgt); ++seq) {
                if (llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq) >= 0) {
                    e.all_sequences_empty = false;
                    break;
                }
            }
        }
        e.media = slot.prompt.tokens.has_media();
        e.identity_available = adaptive_model_identity.has_value();
        e.unmodified_model = params_base.lora_adapters.empty() && slot.lora.empty() &&
                params_base.control_vectors.empty();
        // Adaptive vision has a distinct model identity. Only plain token
        // sequences may pass through the native text snapshot format.
        e.text_only = !mctx || (common_context_is_adaptive(params_base) && !e.media);
        return save ? server_native_slot::save_allowed(e, &error) :
                      server_native_slot::restore_allowed(e, &error);
    }

    // Shared native streaming publication, used by the explicit SLOT_SAVE
    // handler and the opt-in automatic capture so both apply the exact same
    // reservation, target-only, size, quota and no-overwrite gates.
    //
    // `staging` performs validation and RAM admission and owns the transient
    // reservation until it is destroyed. `publish` then holds the store lock
    // and publishes at a complete destination pathname. A refusal never
    // publishes anything and never sends a task result; the caller decides
    // whether the refusal becomes an HTTP error or a logged skip.
    struct native_stream_failure {
        bool alloc_failed = false;
        server_native_slot::automatic_save_skip refusal = server_native_slot::automatic_save_skip::none;
        std::string error;
    };

    struct native_stream_staging {
        bool ok = false;
        native_stream_failure failure;
        llama_tokens tokens; // complete evaluated text prefix
        std::unique_ptr<native_slot_cache_reservation> reservation;
    };

    struct native_stream_publication {
        size_t n_tokens = 0;
        size_t n_bytes  = 0;
        double t_ms     = 0.0;
    };

    // `automatic` only relaxes the request-side `native_stream` flag; every
    // other guard, in particular the target-only/MTP and route-flag checks, is
    // unchanged.
    native_stream_staging stage_native_stream_slot(const server_task & task, server_slot & slot,
            bool automatic) {
        native_stream_staging out;
        const auto refuse = [&out](server_native_slot::automatic_save_skip why, std::string message) {
            out.ok              = false;
            out.failure.refusal = why;
            out.failure.error   = std::move(message);
        };
        try {
            std::string error;
            if (!native_stream_eligible(task, slot, true, error, automatic)) {
                refuse(server_native_slot::automatic_save_skip::failed, std::move(error));
                return out;
            }
            if (!prompt_cache) {
                refuse(server_native_slot::automatic_save_skip::quota_refused,
                        "native streaming save RAM budget is unavailable");
                return out;
            }
            out.reservation = std::make_unique<native_slot_cache_reservation>(prompt_cache.get(),
                    adaptive_slot_ram_budget(params_base.cache_ram_mib));
            const uint64_t save_workspace = server_native_slot::save_workspace_bytes(
                    llama_n_ctx_seq(ctx_tgt));
            if (save_workspace == UINT64_MAX || save_workspace > SIZE_MAX ||
                    !native_slot_cache_reservation::reserve(out.reservation.get(), size_t(save_workspace))) {
                refuse(server_native_slot::automatic_save_skip::quota_refused,
                        "native streaming save workspace exceeds the RAM cache budget");
                return out;
            }
            llama_synchronize(ctx_tgt);
            const auto position = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
            const size_t evaluated = slot.prompt.tokens.size_up_to_pos(position + 1);
            if (position < 0 || slot.prompt.tokens.pos_next(evaluated) != position + 1) {
                refuse(server_native_slot::automatic_save_skip::failed,
                        "native streaming slot has no complete evaluated text prefix");
                return out;
            }
            const size_t state_size = llama_state_seq_get_size_ext(ctx_tgt, slot.id,
                    LLAMA_STATE_SEQ_FLAGS_NONE);
            const bool native_full = !state_size &&
                    llama_remote_native_kvarn_transient_active(ctx_tgt) &&
                    llama_remote_native_kvarn_snapshot_supported(ctx_tgt);
            if (!state_size && !native_full) {
                refuse(server_native_slot::automatic_save_skip::failed,
                        "native streaming target serialization is empty");
                return out;
            }
            out.tokens = slot.prompt.tokens.get_text_tokens();
            out.tokens.resize(evaluated);
            const uint64_t max_bytes = params_base.slot_save_max_bytes > 0
                    ? uint64_t(params_base.slot_save_max_bytes) : SIZE_MAX;
            const uint64_t token_bytes = uint64_t(evaluated) * sizeof(llama_token);
            const uint64_t overhead = 3 * sizeof(uint32_t);
            if (uint64_t(state_size) > max_bytes || token_bytes > max_bytes - uint64_t(state_size) ||
                    overhead > max_bytes - uint64_t(state_size) - token_bytes) {
                refuse(server_native_slot::automatic_save_skip::quota_refused,
                        "native streaming slot exceeds --slot-save-max-mb");
                return out;
            }
            out.ok = true;
            return out;
        } catch (const std::bad_alloc &) {
            out.failure.alloc_failed = true;
            refuse(server_native_slot::automatic_save_skip::failed, "native streaming allocation failed");
            return out;
        } catch (const std::exception & err) {
            refuse(server_native_slot::automatic_save_skip::failed, err.what());
            return out;
        }
    }

    // Returns false with `failure` set on any refusal. The staging reservation
    // must stay alive: the writer allocates its staged body before publication.
    bool publish_native_stream_slot(server_slot & slot, const native_stream_staging & staging,
            const std::string & destination, bool automatic, native_stream_publication & out,
            native_stream_failure & failure) {
        const int64_t started = ggml_time_us();
        const auto refuse = [&failure](server_native_slot::automatic_save_skip why, std::string message) {
            failure.refusal = why;
            failure.error   = std::move(message);
            return false;
        };
        // Set by the retention preflight while the write is still staged. It
        // must outlive the try block: a rejection is raised as an exception.
        bool retention_refused = false;
        try {
            const std::string slot_store = std::filesystem::path(destination).parent_path().string();
            if (slot_store.empty()) {
                return refuse(server_native_slot::automatic_save_skip::no_store,
                        "native streaming slot state directory is unavailable");
            }
            server_route_state_store_lock store(slot_store,
                    server_route_state_store_lock_mode::exclusive);
            if (!store.acquired()) {
                return refuse(server_native_slot::automatic_save_skip::slot_busy,
                        "native streaming slot store is busy");
            }
            // A replacement would orphan the former remote companion. Keep
            // publication append-only, including dangling symlinks, while
            // holding the same store lock used by other publishers.
            std::error_code destination_error;
            const auto status = std::filesystem::symlink_status(
                    std::filesystem::u8path(destination), destination_error);
            if (destination_error && destination_error != std::errc::no_such_file_or_directory) {
                return refuse(server_native_slot::automatic_save_skip::failed,
                        "native streaming destination cannot be inspected");
            }
            if (!destination_error && status.type() != std::filesystem::file_type::not_found) {
                return refuse(server_native_slot::automatic_save_skip::destination_exists,
                        "native streaming destination already exists; choose a new filename");
            }
            const uint64_t max_bytes = params_base.slot_save_max_bytes > 0
                    ? uint64_t(params_base.slot_save_max_bytes) : SIZE_MAX;
            // Durable host-side reference journal. The pending record is written
            // from the staged callback, i.e. after retention admission and
            // before the Xbox SAVE, while this publication still holds the
            // exclusive store lock. Any later failure leaves it pending for
            // reconciliation; the journal is never rewritten or deleted by
            // host-file eviction.
            const bool native_pair = llama_remote_native_kvarn_transient_active_seq(ctx_tgt, slot.id);
            const auto registry_lock_held = [&store](const std::string & path) {
                return store.owns_exclusive_for(path);
            };
            server_native_refs::record registry_entry;
            bool registry_pending = false;
            server_route_state_staged_callback staged_callback;
            if (native_pair) {
                staged_callback = [&](const char * staged_path, size_t staged_bytes) {
                    std::string key_error;
                    if (registry_entry.key.empty() && !server_native_refs::hash_host_prefix(staged_path, staged_bytes,
                                registry_entry.key, &key_error)) {
                        SRV_WRN("native reference journal: host prefix key failed: %s\n", key_error.c_str());
                        return false;
                    }
                    registry_entry.st        = server_native_refs::state::pending;
                    registry_entry.host_file = std::filesystem::path(destination).filename().string();
                    registry_entry.n_tokens  = staging.tokens.size();
                    registry_entry.split_p   = slot.position_split_p;
                    registry_entry.native    = true;
                    registry_entry.timestamp = server_native_refs::timestamp_now();
                    registry_entry.src       = automatic ? server_native_refs::source::auto_save
                                                         : server_native_refs::source::explicit_save;
                    std::string journal_error;
                    if (!server_native_refs::append(slot_store, registry_entry,
                                registry_lock_held, &journal_error)) {
                        SRV_WRN("native reference journal: pending record refused: %s\n",
                                journal_error.c_str());
                        return false;
                    }
                    registry_pending = true;
                    return true;
                };
            }
            auto limit_plan = std::make_shared<unified_snapshot_limit_plan>();
            limit_plan->dir = slot_store;
            limit_plan->store_lock = &store;
            limit_plan->just_written = destination;
            limit_plan->max_count = params_base.slot_save_max_count;
            limit_plan->max_bytes = params_base.slot_save_max_bytes;
            server_route_state_rotation_callback rotate_callback;
            const char * single_owner = std::getenv("GGML_RKVA_NATIVE_ROTATE_SINGLE_OWNER");
            if (native_pair && server_native_rotation::enabled(single_owner,
                    llama_remote_native_store_supported(ctx_tgt))) {
                rotate_callback = [&](const char * staged_path, size_t staged_bytes, uint64_t incoming_bytes) {
                    std::string error;
                    if (!server_native_refs::hash_host_prefix(staged_path, staged_bytes, registry_entry.key, &error)) {
                        SRV_WRN("native rotation: cannot hash staged state: %s\n", error.c_str());
                        return false;
                    }
                    const auto incoming_key = server_native_rotation::decode_key(registry_entry.key);
                    std::set<std::string> skipped;
                    for (;;) {
                        const bool host_fits = limit_plan->prepare(incoming_bytes);
                        if (!host_fits && !limit_plan->quota_blocked) return false;
                        const auto journal = server_native_refs::load(server_native_refs::journal_path(slot_store));
                        if (!journal.ok || journal.truncated_tail) {
                            SRV_WRN("native rotation: reference journal requires recovery: %s\n", journal.error.c_str());
                            return false;
                        }
                        auto candidates = server_native_rotation::candidates(journal.records, registry_entry.key);
                        candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](const auto & item) {
                            return skipped.count(item.key) != 0;
                        }), candidates.end());
                        bool retired = false;
                        for (size_t offset = 0; offset < candidates.size() || offset == 0; offset += 63) {
                            const size_t count = std::min<size_t>(63, candidates.size() - offset);
                            std::vector<uint8_t> keys((count + 1) * 32);
                            std::memcpy(keys.data(), incoming_key.data(), 32);
                            for (size_t i = 0; i < count; ++i)
                                std::memcpy(keys.data() + (i + 1) * 32, candidates[offset + i].bytes.data(), 32);
                            ggml_remote_native_store_info info{};
                            if (!llama_remote_native_store_status(ctx_tgt, keys.data(), uint32_t(count + 1), &info)) {
                                SRV_WRN("%s", "native rotation: Xbox quota query failed\n");
                                return false;
                            }
                            const int selected = server_native_rotation::select(info, count, host_fits);
                            if (selected == -1) return true;
                            if (selected < 0) continue;
                            const auto & victim = candidates[offset + size_t(selected)];
                            size_t removed = 0;
                            const auto result = server_native_rotation::retire(victim, slot_store, store,
                                [&](const std::filesystem::path & path, const std::string & expected) {
                                    try {
                                        const auto file = server_route_state_read(path.string(), UINT64_MAX,
                                                                                  UINT32_MAX, false, &store);
                                        std::string key;
                                        return file.has_native_remote_marker && file.native_remote && file.state_bytes &&
                                            server_native_refs::hash_host_prefix(path.string(), file.state_bytes, key, &error) &&
                                            key == expected;
                                    } catch (const std::exception &) { return false; }
                                }, [&](const uint8_t * key, bool partial) { return llama_remote_native_store_verify(ctx_tgt, key, partial); },
                                [&](const uint8_t * key) { return llama_remote_native_store_retire(ctx_tgt, key); },
                                server_native_rotation::sync_directory,
                                removed, error);
                            if (result == server_native_rotation::retirement_result::skipped) {
                                skipped.insert(victim.key); retired = true; break;
                            }
                            if (result == server_native_rotation::retirement_result::failed) {
                                SRV_WRN("native rotation: %s\n", error.c_str());
                                return false;
                            }
                            SRV_INF("native rotation: retired snapshot key %s and %zu host file(s)\n",
                                    victim.key.c_str(), removed);
                            if (!victim.retirement.execute) skipped.insert(victim.key);
                            retired = true;
                            break;
                        }
                        if (!retired) {
                            SRV_WRN("%s", "native rotation: no safe unpinned candidate satisfies the quota\n");
                            return false;
                        }
                    }
                };
            }
            // The retention plan is the authoritative quota admission; report a
            // rejection as such instead of a generic write failure.
            const size_t nwrite = server_route_state_save(ctx_tgt, slot.id, staging.tokens,
                    *adaptive_model_identity, destination, max_bytes, 0, nullptr,
                    [limit_plan, &retention_refused](uint64_t incoming) {
                        const bool admitted = limit_plan->prepare(incoming);
                        retention_refused = !admitted;
                        return admitted;
                    },
                    [limit_plan]() { return limit_plan->commit(); }, &store, nullptr, slot.position_split_p,
                    staged_callback, rotate_callback);
            if (!nwrite) {
                return refuse(retention_refused ? server_native_slot::automatic_save_skip::quota_refused
                                                : server_native_slot::automatic_save_skip::failed,
                        "native streaming host/Xbox pair save failed");
            }
            // Host publication succeeded. Upgrade the pending journal record to
            // committed while the same store lock is still held. A failure here
            // leaves the pending record for reconciliation; it never undoes or
            // hides the published pair.
            if (registry_pending) {
                server_native_refs::record committed = registry_entry;
                committed.st        = server_native_refs::state::committed;
                committed.timestamp = server_native_refs::timestamp_now();
                std::string journal_error;
                if (!server_native_refs::append(slot_store, committed, registry_lock_held, &journal_error)) {
                    SRV_WRN("native reference journal: committed record failed (%s); pending record kept for reconciliation\n",
                            journal_error.c_str());
                }
            }
            out.n_tokens = staging.tokens.size();
            out.n_bytes  = nwrite;
            out.t_ms     = (ggml_time_us() - started) / 1000.0;
            return true;
        } catch (const std::bad_alloc &) {
            failure.alloc_failed = true;
            return refuse(server_native_slot::automatic_save_skip::failed,
                    "native streaming allocation failed");
        } catch (const std::exception & err) {
            return refuse(retention_refused ? server_native_slot::automatic_save_skip::quota_refused
                                            : server_native_slot::automatic_save_skip::failed,
                    err.what());
        }
    }

    void save_native_stream_slot(const server_task & task, server_slot & slot) {
        const auto staging = stage_native_stream_slot(task, slot, false);
        if (!staging.ok) {
            const auto type = staging.failure.alloc_failed ? ERROR_TYPE_SERVER : ERROR_TYPE_INVALID_REQUEST;
            send_error(task, std::string("Unable to save slot: ") + staging.failure.error, type);
            return;
        }
        native_stream_publication publication;
        native_stream_failure failure;
        if (!publish_native_stream_slot(slot, staging, task.slot_action.filepath, false,
                publication, failure)) {
            const auto type = failure.alloc_failed ? ERROR_TYPE_SERVER : ERROR_TYPE_INVALID_REQUEST;
            send_error(task, std::string("Unable to save slot: ") + failure.error, type);
            return;
        }
        auto res = std::make_unique<server_task_result_slot_save_load>();
        res->id       = task.id;
        res->id_slot  = task.slot_action.id_slot;
        res->filename = task.slot_action.filename;
        res->is_save  = true;
        res->n_tokens = publication.n_tokens;
        res->n_bytes  = publication.n_bytes;
        res->t_ms     = publication.t_ms;
        queue_results.send(std::move(res));
    }

    // Admission only: the native reader still verifies RKVK and the Xbox pair.
    static bool legacy_native_stream_layout_compatible(const std::string & source_layout,
            const std::string & target_layout, const std::string & source_model,
            const std::string & target_model, bool native_marker, uint32_t source_ctx,
            uint32_t target_ctx, uint32_t source_p, uint32_t target_p) {
        if (!native_marker || source_model.empty() || source_model != target_model ||
                source_ctx != target_ctx || source_p == 0 || source_p != target_p || source_p >= source_ctx) {
            return false;
        }
        try {
            auto source = common_json::parse(source_layout);
            auto target = common_json::parse(target_layout);
            if (!source.is_object() || !target.is_object() || !source.value("mixed_kv", false) ||
                    source.contains("native_companion_format") || target.contains("mixed_kv") ||
                    target.at("native_companion_format").get<int32_t>() != 0 ||
                    target.at("native_companion_split_p").get<uint32_t>() != target_p ||
                    source.at("mixed_kvarn_type").get<int32_t>() != LLAMA_KVARN_K4V4_G128 ||
                    target.at("native_companion_kvarn_type").get<int32_t>() != LLAMA_KVARN_K4V4_G128 ||
                    source.at("mixed_kvarn_bits_k").get<int32_t>() != 4 ||
                    source.at("mixed_kvarn_bits_v").get<int32_t>() != 4 ||
                    target.at("native_companion_kvarn_bits_k").get<int32_t>() != 4 ||
                    target.at("native_companion_kvarn_bits_v").get<int32_t>() != 4 ||
                    source.value("native_global_tail_tokens", 0u) != target.value("native_global_tail_tokens", 0u)) {
                return false;
            }
            const auto & layers = source.at("mixed_remote_layers");
            const int32_t layer_count = source.at("mixed_layer_count").get<int32_t>();
            if (!layers.is_array() || layers.empty() || layer_count <= 0 || layers.size() > size_t(layer_count)) return false;
            std::unordered_set<int32_t> seen;
            int32_t quant = -1;
            for (const auto & layer : layers) {
                const int32_t id = layer.at("layer").get<int32_t>();
                const int32_t k = layer.at("type_k").get<int32_t>();
                const int32_t v = layer.at("type_v").get<int32_t>();
                if (id < 0 || id >= layer_count || !seen.insert(id).second || k != v ||
                        (k != int32_t(GGML_TYPE_Q4_0) && k != int32_t(GGML_TYPE_Q8_0)) ||
                        (quant != -1 && quant != k)) return false;
                quant = k;
            }
            for (const char * key : {"mixed_kv", "mixed_kvarn_type", "mixed_kvarn_bits_k",
                    "mixed_kvarn_bits_v", "mixed_layer_count", "mixed_remote_layers",
                    "native_global_tail_tokens", "type_k_aux", "type_v_aux"}) source.erase(key);
            for (const char * key : {"native_companion_format", "native_companion_split_p",
                    "native_companion_kvarn_type", "native_companion_kvarn_bits_k",
                    "native_companion_kvarn_bits_v", "native_global_tail_tokens", "type_k_aux", "type_v_aux"}) target.erase(key);
            return source == target;
        } catch (const std::exception &) {
            return false;
        }
    }

    bool restore_native_stream_slot(const server_task & task, server_slot & slot,
            const std::string * automatic_path = nullptr, const llama_tokens * request = nullptr,
            bool * loader_called = nullptr) {
        const int64_t started = ggml_time_us();
        if (loader_called) *loader_called = false;
        bool mutated = false;
        const bool automatic = automatic_path != nullptr;
        const std::string & state_path = automatic ? *automatic_path : task.slot_action.filepath;
        try {
            std::string error;
            if (!native_stream_eligible(task, slot, false, error, automatic)) {
                throw std::runtime_error(error);
            }
            if (!prompt_cache) {
                throw std::runtime_error("native streaming RAM budget is unavailable");
            }
            native_slot_cache_reservation reservation(prompt_cache.get(),
                    adaptive_slot_ram_budget(params_base.cache_ram_mib), automatic);
            const uint64_t workspace = 48ULL * 1024 * 1024 +
                    uint64_t(llama_n_ctx_seq(ctx_tgt)) * 512;
            if (workspace > SIZE_MAX ||
                    !native_slot_cache_reservation::reserve(&reservation, size_t(workspace))) {
                throw std::runtime_error("native streaming workspace exceeds the RAM cache budget");
            }
            const auto path = std::filesystem::u8path(state_path);
            std::error_code ec;
            const auto status = std::filesystem::symlink_status(path, ec);
            if (ec || std::filesystem::is_symlink(status) ||
                    !std::filesystem::is_regular_file(status)) {
                throw std::runtime_error("native streaming slot is not a regular file");
            }
            const uint64_t max_bytes = params_base.slot_save_max_bytes > 0
                    ? uint64_t(params_base.slot_save_max_bytes) : SIZE_MAX;
            server_route_state_lease reference(state_path,
                    server_route_state_lock_mode::reference);
            if (!reference.acquired()) {
                throw std::runtime_error("native streaming slot is busy");
            }
            auto file = server_route_state_read(state_path, max_bytes, slot.n_ctx, false);
            if (!adaptive_model_identity.has_value() || file.model != adaptive_model_identity->fingerprint()) {
                throw std::runtime_error("native streaming slot model identity differs");
            }
            const std::string target_layout = common_prompt_cache_layout(ctx_tgt);
            if (file.layout != target_layout && !legacy_native_stream_layout_compatible(
                    file.layout, target_layout, file.model, adaptive_model_identity->fingerprint(),
                    file.has_native_remote_marker && file.native_remote, file.source_ctx,
                    llama_n_ctx_seq(ctx_tgt), file.native_split_p, slot.position_split_p)) {
                throw std::runtime_error("native streaming slot layout differs");
            }
            if (automatic && (!request || !file.has_native_remote_marker || !file.native_remote ||
                    file.source_ctx != llama_n_ctx_seq(ctx_tgt) ||
                    file.native_split_p != slot.position_split_p ||
                    !server_native_slot::automatic_prefix(file.tokens, *request))) {
                throw std::runtime_error("native automatic snapshot no longer matches the request");
            }
            if (!file.tokens.size() || file.tokens.size() > (size_t) slot.n_ctx ||
                    file.position < 0 || uint64_t(file.position) + 1 != file.tokens.size()) {
                throw std::runtime_error("native streaming slot tokens are invalid");
            }
            server_tokens restored(file.tokens, mctx != nullptr);
            if (!restored.validate(ctx_tgt)) {
                throw std::runtime_error("native streaming slot tokens do not validate");
            }
            llama_tokens loaded(file.tokens.size());
            size_t count = 0;
            struct reservation_guard {
                llama_context * ctx;
                ~reservation_guard() {
                    llama_state_seq_set_native_restore_reservation(ctx, nullptr, nullptr);
                }
            } guard{ctx_tgt};
            llama_state_seq_set_native_restore_reservation(ctx_tgt,
                    &native_slot_cache_reservation::reserve, &reservation);
            // From this point the core may send a restore/reset and poison the
            // backend even if it returns zero. Never retry a local candidate.
            mutated = true;
            const size_t read = server_native_slot::invoke_native_loader(loader_called, [&]() {
                return llama_state_seq_load_file_streaming_native(ctx_tgt,
                        state_path.c_str(), slot.id, loaded.data(), loaded.size(),
                        &count, file.state_bytes, file.state_checksum);
            });
            if (read != file.state_bytes || count != file.tokens.size() || loaded != file.tokens ||
                    !llama_state_seq_restore_was_native(ctx_tgt) ||
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) != file.position) {
                throw std::runtime_error("native streaming host/Xbox pair restore failed or was not native");
            }
            slot.prompt.clear();
            slot.prompt.tokens = std::move(restored);
            slot.just_restored = true;
            slot.bootstrap_pending = false;
            slot.logits_last.clear();
            slot.logits_last_n_tokens = -1;
            slot.restored_logits.clear();
            if (automatic) {
                slot.prompt_cache_source = "disk";
                slot.prompt_cache_reason = "native_snapshot_restore";
                SLT_INF(slot, "auto-restore: native snapshot reused %zu tokens from %s\n", count, state_path.c_str());
                return true;
            }
            auto res = std::make_unique<server_task_result_slot_save_load>();
            res->id       = task.id;
            res->id_slot  = task.slot_action.id_slot;
            res->filename = task.slot_action.filename;
            res->is_save  = false;
            res->n_tokens = count;
            res->n_bytes  = file.file_bytes;
            res->t_ms     = (ggml_time_us() - started) / 1000.0;
            queue_results.send(std::move(res));
            return true;
        } catch (const std::bad_alloc &) {
            if (mutated) {
                if (!server_native_slot::clear_failed_restore(slot)) {
                    SLT_ERR(slot, "%s", "native restore cleanup failed; slot quarantined\n");
                }
            }
            if (automatic) {
                SLT_WRN(slot, "%s", "auto-restore: native streaming allocation failed\n");
            } else {
                send_error(task, "Unable to restore slot: native streaming allocation failed", ERROR_TYPE_INVALID_REQUEST);
            }
        } catch (const std::exception & err) {
            if (mutated) {
                if (!server_native_slot::clear_failed_restore(slot)) {
                    SLT_ERR(slot, "%s", "native restore cleanup failed; slot quarantined\n");
                }
            }
            if (automatic) {
                SLT_WRN(slot, "auto-restore: native streaming failed: %s\n", err.what());
            } else {
                send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
            }
        }
        return false;
    }

    void route_slot_state(const server_task & task, server_slot & slot, bool save) {
        const int64_t started = ggml_time_us();
        bool restored_memory = false;
        try {
            // KVarN children are valid transfer endpoints for the fixed no-MTP
            // long tier. Their native state restores through the same bounded
            // streaming path; a q4_0 source is converted explicitly first.
            if (!adaptive_model_identity || params_base.n_parallel != 1 || mctx ||
                    !params_base.lora_adapters.empty() || !slot.lora.empty() ||
                    !params_base.control_vectors.empty() || params_base.kv_paged ||
                    params_base.kv_tail_tokens != "0") {
                throw std::runtime_error("router streaming state requires identified, unmodified text model and standard KV");
            }
            if (!save && task.slot_action.route_target_no_mtp && (ctx_dft || common_context_is_adaptive(params_base))) {
                throw std::runtime_error("router target-only restore requires a fixed no-MTP child");
            }
            adaptive_model_identity->verify_sources();
            // Account transfer/index/staging, token vectors and context-sized
            // metadata. Disk payload bytes are not a RAM reservation. Keep the
            // explicit adaptive snapshot's separate five-copy guard unchanged.
            const uint64_t workspace = (save ? 16ULL : 48ULL)*1024*1024 +
                    uint64_t(llama_n_ctx_seq(ctx_tgt))*(save ? 16 : 512);
            const uint64_t ram_budget = adaptive_slot_ram_budget(params_base.cache_ram_mib);
            native_slot_cache_reservation reservation(prompt_cache.get(), ram_budget);
            if (!prompt_cache || workspace > SIZE_MAX ||
                    !native_slot_cache_reservation::reserve(&reservation, size_t(workspace))) {
                throw std::runtime_error("router streaming workspace exceeds RAM budget");
            }
            const uint64_t max_bytes = params_base.slot_save_max_bytes > 0 ?
                    uint64_t(params_base.slot_save_max_bytes) : SIZE_MAX;
            const std::string route_store = std::filesystem::path(task.slot_action.filepath).parent_path().string();
            if (route_store.empty()) {
                throw std::runtime_error("router state directory is unavailable");
            }
            size_t bytes = 0;
            size_t count = 0;
            std::string result_filename = task.slot_action.filename;
            if (save) {
                llama_synchronize(ctx_tgt);
                const auto position = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                const size_t evaluated = slot.prompt.tokens.size_up_to_pos(position + 1);
                if (position < 0 || slot.prompt.tokens.has_media() ||
                        slot.prompt.tokens.pos_next(evaluated) != position + 1) {
                    throw std::runtime_error("router source has no complete evaluated text prefix");
                }
                auto tokens = slot.prompt.tokens.get_text_tokens();
                tokens.resize(evaluated);
                if (task.slot_action.route_state_reuse) {
                    if (auto existing = auto_find_exact_snapshot(tokens)) {
                        // The index/identity probe above is metadata-only.
                        // Verify the one selected object once, immediately
                        // before announcing reuse; the restore loader is not
                        // involved because this path only hands the object to
                        // another child.
                        auto verified = read_unified_snapshot(existing->state_path, true);
                        if (!verified || !route_snapshot_is_generic(*verified) ||
                                verified->model != adaptive_model_identity->fingerprint() ||
                                !common_prompt_cache_layout_reusable(verified->layout, common_prompt_cache_layout(ctx_tgt)) ||
                                verified->tokens != tokens) {
                            verified.reset();
                        }
                        if (!verified) {
                            // Treat an invalid selected object as a miss and
                            // create the normal route snapshot under the same
                            // pre-publication budget transaction.
                        } else {
                        server_route_state_lease reference(existing->state_path,
                                server_route_state_lock_mode::reference);
                        if (!reference.acquired()) {
                            throw std::runtime_error("compatible unified snapshot is busy");
                        }
                        result_filename = std::filesystem::path(verified->state_path).filename().string();
                        bytes = verified->file_bytes;
                        count = verified->tokens.size();
                        SLT_INF(slot, "router snapshot reused: path=%s checksum=%" PRIu64 " inode-independent=atomic\n",
                                verified->state_path.c_str(), verified->state_checksum);
                        }
                    }
                }
                if (bytes == 0) {
                server_route_state_store_lock store(route_store, server_route_state_store_lock_mode::exclusive);
                if (!store.acquired()) {
                    throw std::runtime_error("router snapshot store is busy");
                }
                auto limit_plan = std::make_shared<unified_snapshot_limit_plan>();
                limit_plan->dir = route_store;
                limit_plan->store_lock = &store;
                limit_plan->just_written = task.slot_action.filepath;
                limit_plan->max_count = params_base.slot_save_max_count;
                limit_plan->max_bytes = params_base.slot_save_max_bytes;
                bytes = server_route_state_save(ctx_tgt, slot.id, tokens, *adaptive_model_identity,
                        task.slot_action.filepath, max_bytes, 0, nullptr,
                        [limit_plan](uint64_t incoming) { return limit_plan->prepare(incoming); },
                        [limit_plan]() { return limit_plan->commit(); }, &store, nullptr);
                count = tokens.size();
                }
            } else {
                // A nonempty target is not silently erased. The router should
                // restore immediately after loading the new child.
                if (!slot.prompt.tokens.empty() || llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) >= 0) {
                    throw std::runtime_error("router streaming restore destination is not empty");
                }
                for (uint32_t seq = 0; seq < llama_n_seq_max(ctx_tgt); ++seq) {
                    if (llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq) >= 0) {
                        throw std::runtime_error("router streaming restore context is not empty");
                    }
                }
                server_route_state_lease reference(task.slot_action.filepath,
                        server_route_state_lock_mode::reference);
                if (!reference.acquired()) {
                    throw std::runtime_error("router state is busy");
                }
                auto file = server_route_state_read(task.slot_action.filepath, max_bytes, slot.n_ctx, false);
                if (file.model != adaptive_model_identity->fingerprint()) {
                    throw std::runtime_error("router state model identity differs");
                }
                std::unique_ptr<server_route_state_lease> converted_reference;
                std::string restore_path = task.slot_action.filepath;
                if (file.layout != common_prompt_cache_layout(ctx_tgt)) {
                    // Explicit, restricted q4_0 -> native compact conversion.
                    // The converted snapshot is persisted with provenance and
                    // reused on later restores; this is a lossy conversion, not
                    // a native prefill.
                    const std::string converted = convert_route_snapshot(file, &reference);
                    if (converted.empty()) {
                        throw std::runtime_error("router state layout differs and no conversion is available");
                    }
                    converted_reference = std::make_unique<server_route_state_lease>(
                            converted, server_route_state_lock_mode::reference);
                    if (!converted_reference->acquired()) {
                        throw std::runtime_error("converted router state is busy");
                    }
                    file = server_route_state_read(converted, max_bytes, slot.n_ctx, false);
                    if (file.model != adaptive_model_identity->fingerprint() ||
                            file.layout != common_prompt_cache_layout(ctx_tgt)) {
                        throw std::runtime_error("converted router state identity or layout differs");
                    }
                    restore_path = converted;
                }
                if (file.tokens.size() > llama_n_ctx_seq(ctx_tgt)) {
                    throw std::runtime_error("router state tokens do not fit destination context");
                }
                server_prompt candidate;
                candidate.tokens.insert(file.tokens);
                if (!candidate.tokens.validate(ctx_tgt) || candidate.tokens.pos_next() != file.position + 1) {
                    throw std::runtime_error("router state tokens are invalid");
                }
                llama_tokens loaded(file.tokens.size());
                // The fixed workspace reservation above does not cover the
                // materialized RKVK trailer. Reserve the measured staged+owner
                // peak before the loader allocates it.
                if (!prompt_cache) {
                    throw std::runtime_error("router native streaming RAM budget is unavailable");
                }
                struct native_reservation_guard {
                    llama_context * ctx;
                    ~native_reservation_guard() {
                        llama_state_seq_set_native_restore_reservation(ctx, nullptr, nullptr);
                    }
                } native_guard{ctx_tgt};
                llama_state_seq_set_native_restore_reservation(ctx_tgt,
                        &native_slot_cache_reservation::reserve, &reservation);
                const size_t read = llama_state_seq_load_file_streaming(ctx_tgt, restore_path.c_str(),
                        slot.id, loaded.data(), loaded.size(), &count, file.state_bytes, file.state_checksum);
                restored_memory = read != 0;
                if (read != file.state_bytes || count != file.tokens.size() || loaded != file.tokens ||
                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) != file.position) {
                    throw std::runtime_error("router native streaming restore failed");
                }
                // Whole evaluated prefix + a new suffix needs no rewind, even
                // for recurrent models. Normal prompt checkpoints are created
                // during the suffix and remain available for subsequent turns.
                slot.prompt = std::move(candidate);
                slot.just_restored = true;
                const auto target_mtp = llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt));
                slot.bootstrap_pending = ctx_dft && target_mtp.managed;
                if (slot.bootstrap_pending) {
                    SLT_INF(slot, "%s", "unified target-only snapshot restored; MTP bootstrap required before generation\n");
                }
                slot.prompt_cache_source = "disk";
                slot.prompt_cache_reason = "unified_snapshot_restore";
                slot.logits_last.clear();
                slot.logits_last_n_tokens = -1;
                slot.restored_logits.clear();
                bytes = file.file_bytes;
            }
            SLT_INF(slot, "router streaming %s: tokens=%zu bytes=%zu buffer=8388608 workspace=%" PRIu64 "\n",
                    save ? "save" : "restore", count, bytes, workspace);
            auto result = std::make_unique<server_task_result_slot_save_load>();
            result->id = task.id;
            result->id_slot = slot.id;
            result->filename = result_filename;
            result->is_save = save;
            result->n_tokens = count;
            result->n_bytes = bytes;
            result->t_ms = (ggml_time_us() - started)/1000.0;
            queue_results.send(std::move(result));
        } catch (const std::exception & error) {
            if (restored_memory) { slot.prompt_clear(); }
            send_error(task, std::string("Unable to transfer router state: ") + error.what(), ERROR_TYPE_SERVER);
        }
    }

    // Optional SCKP v1 appendix after the llama sequence-state payload. Historical
    // recurrent/SWA state cannot be reconstructed from the final state alone.
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353;
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template<typename Buffer>
    static bool ckpt_read_buf(std::ifstream & ifs, Buffer & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // Validate against the actual remaining bytes before allocating.
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n_read > n_avail || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template<typename Buffer>
    static void ckpt_write_buf(std::ofstream & ofs, const Buffer & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        if (slot.prompt.checkpoints.size() > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        std::ofstream ofs(std::filesystem::u8path(filepath), std::ios::binary | std::ios::app);
        if (!ofs) {
            SRV_WRN("failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        // close can report a delayed write failure as well.
        ofs.close();
        if (!ofs) {
            SRV_WRN("failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SRV_INF("appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // Returns bytes consumed, or zero for an absent/unusable optional appendix.
    // Parse into a temporary list so a truncated appendix cannot admit a prefix.
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_prompt & prompt, bool publish = true) const {
        try {
            std::ifstream ifs(std::filesystem::u8path(filepath), std::ios::binary | std::ios::ate);
            const auto end = ifs.tellg();
            if (!ifs || end < 0 || uint64_t(end) < offset || !ifs.seekg(offset)) {
                return 0;
            }
            const size_t n_avail = size_t(end) - offset;
            size_t n_read = 0;
            uint32_t magic   = 0;
            uint32_t version = 0;
            uint32_t count   = 0;
            if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
                return 0;
            }
            // Each entry needs at least its metadata and three blob lengths.
            constexpr size_t entry_min = sizeof(int64_t) + 2 * sizeof(llama_pos) + 3 * sizeof(uint64_t);
            if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
                !ckpt_read(ifs, &count, sizeof(count), n_read) || n_read > n_avail ||
                count > (n_avail - n_read) / entry_min) {
                SRV_WRN("invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;
            const size_t limit = size_t(std::max(0, params_base.n_ctx_checkpoints));
            for (uint32_t i = 0; i < count; ++i) {
                common_prompt_checkpoint cur;
                cur.id_task = -1;
                if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                    !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                    !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                    !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                    !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                    !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                    SRV_WRN("truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                    return 0;
                }
                if (cur.n_tokens <= 0 || cur.n_tokens > prompt.n_tokens() ||
                    cur.pos_min < 0 || cur.pos_max < cur.pos_min ||
                    cur.pos_max >= prompt.tokens.pos_next() || cur.empty()) {
                    SRV_WRN("invalid context checkpoint metadata in '%s' - ignored\n", filepath.c_str());
                    return 0;
                }
                checkpoints.push_back(std::make_shared<const common_prompt_checkpoint>(std::move(cur)));
                if (checkpoints.size() > limit) {
                    checkpoints.pop_front();
                }
            }
            // Do not test-load draft state here: that would mutate the live slot.
            // The existing checkpoint transaction validates target, owned draft,
            // and speculative state together before committing any component.
            if (publish) {
                prompt.checkpoints = std::move(checkpoints);
            }
            SRV_INF("parsed %zu context checkpoint(s) from '%s'\n", prompt.checkpoints.size(), filepath.c_str());
            return n_read;
        } catch (const std::exception & err) {
            SRV_WRN("unable to read context checkpoint appendix in '%s': %s - ignored\n", filepath.c_str(), err.what());
            return 0;
        }
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        adaptive_slot_cache_reservation reservation;
        try {
            if (slot.draft_owns_state) {
                const size_t draft_size = llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
                const size_t workspace = adaptive_slot_working_bytes(draft_size);
                if (!draft_size || workspace > adaptive_slot_ram_budget(params_base.cache_ram_mib) ||
                        !reservation.acquire(prompt_cache.get(), workspace, true)) {
                    return false;
                }
                data_dft.resize(draft_size);
                if (llama_state_seq_get_data_ext(
                            ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                    return false;
                }
            }
            common_speculative_get_state(spec.get(), slot.id, data_spec);
        } catch (const std::exception & err) {
            SLT_WRN(slot, "failed to prepare draft state: %s\n", err.what());
            return false;
        }
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(std::filesystem::u8path(filepath), std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        ofs.close();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // Parse without touching live memory; the target, owned draft, and speculative
    // plans are committed together only after the entire slot file validates.
    size_t read_slot_draft(const std::string & filepath, size_t offset, server_prompt_data & data,
                           adaptive_slot_cache_reservation & reservation) const {
        std::ifstream ifs(std::filesystem::u8path(filepath), std::ios::binary | std::ios::ate);
        const auto end = ifs.tellg();
        if (!ifs || end < 0 || uint64_t(end) < offset || !ifs.seekg(offset)) {
            throw std::runtime_error("unable to read slot draft appendix");
        }
        const size_t n_avail = size_t(end) - offset;
        if (n_avail == 0) {
            return 0; // legacy slot file without a live draft appendix
        }
        const size_t workspace = adaptive_slot_working_bytes(n_avail);
        if (workspace > adaptive_slot_ram_budget(params_base.cache_ram_mib) ||
                !reservation.acquire(prompt_cache.get(), workspace, true)) {
            throw std::runtime_error("slot draft appendix exceeds the restore memory budget");
        }
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC ||
            !ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data.drft, n_avail, n_read) ||
            !ckpt_read_buf(ifs, data.spec, n_avail, n_read) || n_read != n_avail) {
            throw std::runtime_error("invalid slot draft appendix");
        }
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    if (!select_adaptive_context(task)) {
                        break;
                    }

                    if (common_context_is_adaptive(params_base) &&
                            (task.context_profile != active_context_profile ||
                             needs_media_mode(task) != adaptive_media_mode ||
                             (ctx_tgt && llama_wavefront_context_poisoned(ctx_tgt)))) {
                        if (!adaptive_slots_idle()) {
                            SRV_DBG("adaptive profile transition waits for idle slots, id_task = %d\n", id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!adaptive_stage_pure_disk_prefix(task) ||
                                !switch_adaptive_context(task.context_profile, &task)) {
                            send_error(task, "adaptive context profile transition failed", ERROR_TYPE_SERVER);
                            break;
                        }
                    }

                    if (elastic_paged_context && get_context_reservation(task) > n_ctx) {
                        send_error(task.id,
                                   string_format("request (%d tokens plus output) exceeds the shared context size (%d tokens)",
                                                 task.n_tokens(), n_ctx),
                                   ERROR_TYPE_EXCEED_CONTEXT_SIZE,
                                   task.n_tokens(), n_ctx);
                        break;
                    }

                    if (elastic_paged_context && !has_context_reservation(task)) {
                        SRV_DBG("deferring task: paged KV reservation exceeds an active admission limit, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_slot_start = ggml_time_us();
                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task),
                            prompt_cache.get(), uses_mtp() ? 0 : UINT32_MAX);

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        const bool all_unusable = !slots.empty() &&
                                std::all_of(slots.begin(), slots.end(), [](const server_slot & candidate) {
                                    return candidate.prompt_cleanup_failed;
                                });
                        if (all_unusable) {
                            send_error(task, "slot memory cleanup failed; context must be recreated", ERROR_TYPE_SERVER);
                            break;
                        }
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->prompt_cleanup_failed) {
                        send_error(task, "slot memory cleanup failed; context must be recreated", ERROR_TYPE_SERVER);
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            const size_t usable_children = std::count_if(slots.begin(), slots.end(),
                                    [&](const server_slot & candidate) {
                                        return candidate.id != slot->id && !candidate.prompt_cleanup_failed;
                                    });
                            if (usable_children < n_child_tasks) {
                                send_error(task, "slot memory cleanup failed; not enough usable slots", ERROR_TYPE_SERVER);
                                break;
                            }
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    slot->stats.cache_slot_ms = 0.0;
                    slot->stats.cache_ram_save_ms = 0.0;
                    slot->stats.cache_ram_load_ms = 0.0;
                    slot->stats.cache_ram_restore_prepare_ms = 0.0;
                    slot->stats.cache_ram_restore_commit_ms = 0.0;
                    slot->stats.cache_ram_update_ms = 0.0;
                    slot->stats.cache_checkpoint_restore_ms = 0.0;
                    slot->stats.cache_checkpoint_prepare_ms = 0.0;
                    slot->stats.cache_checkpoint_commit_ms = 0.0;

                    // the task is not deferred past this point
                    bool update_cache = plan.update_cache;
                    if (rkva_ahead_adopted_) {
                        bool committed = false;
                        if (prompt_cache) {
                            for (const auto & state : prompt_cache->states) {
                                const bool checkpoint_present = std::any_of(state.prompt.checkpoints.begin(), state.prompt.checkpoints.end(),
                                        [&](const auto & checkpoint) { return checkpoint == rkva_ahead_checkpoint_; });
                                if (!checkpoint_present || state.layout_tgt != mixed_handoff_source_.source_layout ||
                                        state.prompt.tokens.has_media() || state.prompt.tokens.size() < rkva_ahead_->target() ||
                                        task.tokens.has_media() || task.tokens.size() < rkva_ahead_->target() ||
                                        !std::equal(rkva_ahead_->tokens().begin(), rkva_ahead_->tokens().end(), state.prompt.tokens.get_tokens().begin()) ||
                                        !std::equal(rkva_ahead_->tokens().begin(), rkva_ahead_->tokens().end(), task.tokens.get_tokens().begin())) continue;
                                server_mixed_kv_handoff::input hi;
                                hi.ctx_tgt = slot->ctx_tgt; hi.ctx_dft = slot->ctx_dft; hi.spec = slot->spec;
                                hi.model = model_tgt; hi.seq_id = slot->id; hi.has_mtmd = slot->mctx != nullptr;
                                hi.source = &mixed_handoff_source_; hi.state = &state; hi.tokens_new = &task.tokens;
                                hi.staged_remote = rkva_ahead_->stage(); hi.staged_tokens = &rkva_ahead_->tokens();
                                const auto result = server_mixed_kv_handoff::try_handoff(hi);
                                if (result.committed) {
                                    slot->prompt.tokens = server_tokens(result.prefix_tokens, false);
                                    slot->prompt.checkpoints.clear();
                                    slot->just_restored = true;
                                    slot->prompt_cache_source = "mixed_handoff";
                                    slot->prompt_cache_reason = "ahead_prefix";
                                    SRV_INF("%s\n", result.marker.c_str());
                                    committed = true;
                                } else {
                                    SRV_WRN("RKVA ahead handoff rejected: %s\n", result.reason.c_str());
                                }
                                break;
                            }
                        }
                        if (committed) {
                            update_cache = false;
                        } else {
                            // Reset the peer before any cold replay into this context.
                            if (!clear_cache_slot(*slot)) {
                                send_error(task, "slot memory cleanup failed; context must be recreated", ERROR_TYPE_SERVER);
                                break;
                            }
                            SRV_WRN("%s", "RKVA ahead unavailable; reset peer and use normal prompt restore\n");
                        }
                        rkva_ahead_adopted_ = false;
                        rkva_ahead_.reset();
                        rkva_ahead_checkpoint_.reset();
                    }
                    // Second auto-save site for when cache_idle_slots is OFF. Persist prior KV
                    // before prompt_save/prompt_load overwrites it; works without --cache-ram too.
                    if (auto_cache_enabled() && !params_base.cache_idle_slots && update_cache) {
                        auto_save_slot_if_useful(*slot);
                    }
                    if (update_cache && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }
                    slot->stats.cache_slot_ms = (ggml_time_us() - t_slot_start) / 1000.0;

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        res->success = common_sampler_reasoning_budget_force(slot->smpl.get());
                        if (!res->success) {
                            res->message = "reasoning is not active";
                        }
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics = get_metrics();

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();
                    const auto adaptive_status = get_adaptive_status();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        json slot_data = slot.to_json(slots_debug == 0);
                        if (adaptive_status.enabled) {
                            slot_data["adaptive_context"] = json {
                                {"enabled",              adaptive_status.enabled},
                                {"profile",              adaptive_status.profile},
                                {"state",                adaptive_status.state},
                                {"context_size",         adaptive_status.context_size},
                                {"context_size_long",    adaptive_status.context_size_long},
                                {"mtp_weights_resident", adaptive_status.mtp_weights_resident},
                            };
                        }
                        slots_data.push_back(std::move(slot_data));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->prompt_cleanup_failed) {
                        send_error(task, "slot memory cleanup failed; context must be recreated", ERROR_TYPE_SERVER);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Explicit target-only native streaming slot. The legacy
                    // LLAMASLT/adaptive path is untouched when the marker is
                    // absent.
                    if (task.slot_action.native_stream) {
                        save_native_stream_slot(task, *slot);
                        break;
                    }

                    if (slot->position_split_p > 0 && llama_remote_native_kvarn_enabled(ctx_tgt) &&
                            (llama_remote_native_kvarn_transient_active_seq(ctx_tgt, slot->id) ||
                             llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id) >=
                                     int64_t(slot->position_split_p))) {
                        send_error(task, "Native overflow save requires native_stream=true for registered publication",
                                   ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // Non-native formats refuse when native overflow is active
                    // without snapshot support.
                    if (llama_remote_native_kvarn_transient_active(ctx_tgt) &&
                            !llama_remote_native_kvarn_snapshot_supported(ctx_tgt)) {
                        send_error(task, "Native KVarN4 overflow save requires native snapshot support", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // The streaming route format is selected by the target-only
                    // marker. The automatic-cache reuse marker only selects it
                    // when that cache is actually enabled; otherwise the legacy
                    // slot API contract is preserved for speculative targets.
                    if (task.slot_action.route_target_no_mtp ||
                            (task.slot_action.route_state_reuse && auto_cache_enabled())) {
                        route_slot_state(task, *slot, true);
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;
                    const std::string slot_store = task.slot_action.route_state_transfer
                        ? std::filesystem::path(filepath).parent_path().string()
                        : params_base.slot_save_path;
                    if (slot_store.empty()) {
                        send_error(task, "Unable to save slot: slot state directory is unavailable", ERROR_TYPE_SERVER);
                        break;
                    }

                    // Legacy writers used to replace paths without the store
                    // lock, possibly overwriting a published native pair.
                    // Unknown/old files are pinned until explicitly managed.
                    server_route_state_store_lock legacy_store(slot_store,
                            server_route_state_store_lock_mode::exclusive_try);
                    if (!legacy_store.acquired()) {
                        send_error(task, "Unable to save slot: slot state store is busy", ERROR_TYPE_SERVER);
                        break;
                    }
                    // Move an eligible local old version aside before any
                    // writer touches the destination. Native pairs, unmarked
                    // files, invalid sidecars and unverified .meta/.ckpt
                    // sidecars fail closed before this point. The guard
                    // restores the old bytes on every failure before commit.
                    const int32_t state_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                    legacy_publication_guard publication(filepath, &legacy_store);
                    std::string publication_error;
                    if (!publication.prepare(state_vocab, publication_error)) {
                        send_error(task, "Unable to save slot: " + publication_error, ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    const bool new_destination = !publication.replacing();
                    const auto remove_rejected_new_slot = [&]() {
                        if (!new_destination) {
                            return;
                        }
                        if (!server_route_state_remove_if_unreferenced(filepath, &legacy_store)) {
                            SRV_WRN("failed to clean up rejected new slot %s\n", filepath.c_str());
                        }
                        std::error_code cleanup_ec;
                        std::filesystem::remove(slot_checkpoints_sidecar_path(filepath), cleanup_ec);
                    };

                    if (common_context_is_adaptive(params_base)) {
                        try {
                            if (!adaptive_model_identity) {
                                throw std::runtime_error("adaptive model identity is unavailable");
                            }
                            if (slot->prompt.tokens.has_media()) {
                                throw std::runtime_error("adaptive slot snapshots require a text-only prompt");
                            }
                            const size_t max_file_bytes = adaptive_slot_max_file_bytes(
                                *slot, ctx_tgt, ctx_dft, params_base.ctx_size_mtp_short, params_base.ctx_size_mtp,
                                adaptive_max_ctx(), params_base.cache_ram_mib, params_base.n_ctx_checkpoints);
                            adaptive_slot_cache_reservation reservation;
                            if (!reservation.acquire(prompt_cache.get(), adaptive_slot_working_bytes(max_file_bytes))) {
                                throw std::runtime_error("adaptive slot snapshot exceeds the global RAM cache budget");
                            }
                            // Omit only auxiliary rollback snapshots when explicitly
                            // requested. Full target, draft and MTP carry stay intact;
                            // runtime checkpoint cadence and memory guards are unchanged.
                            const char * checkpoint_policy = std::getenv("LLAMA_ADAPTIVE_SLOT_SAVE_CHECKPOINTS");
                            const bool include_checkpoints = !checkpoint_policy || std::strcmp(checkpoint_policy, "0") != 0;
                            const auto snapshot = adaptive_slot_capture(
                                *slot, ctx_tgt, ctx_dft, spec.get(), *adaptive_model_identity,
                                active_context_profile, params_base.ctx_size_mtp,
                                params_base.mtp_max_tokens, adaptive_long_ctx, max_file_bytes, include_checkpoints);
                            SLT_INF(*slot, "adaptive slot save auxiliary checkpoints=%zu requested=%d\n",
                                    snapshot.checkpoints.size(), int(include_checkpoints));
                            const auto encoded = adaptive_slot_encode(snapshot, max_file_bytes);
                            const size_t nwrite = adaptive_slot_write_file(filepath, encoded);
                            if (nwrite > 0 && !slot->logits_last.empty() && slot->logits_last_n_tokens == (int32_t) snapshot.n_tokens) {
                                const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                                slot_logits_write(filepath, slot->logits_last, nv, (uint32_t) snapshot.n_tokens);
                            }
                            bool oversized = false;
                            slot_save_enforce_limits(slot_store, params_base.slot_save_max_count,
                                    params_base.slot_save_max_bytes, filepath, oversized, &legacy_store);
                            if (oversized) {
                                remove_rejected_new_slot();
                                throw std::runtime_error("slot snapshot exceeds --slot-save-max-mb; save rejected");
                            }

                            const int64_t t_end = ggml_time_us();
                            const double t_save_ms = (t_end - t_start) / 1000.0;
                            auto res = std::make_unique<server_task_result_slot_save_load>();
                            res->id       = task.id;
                            res->id_slot  = id_slot;
                            res->filename = filename;
                            res->is_save  = true;
                            res->n_tokens = snapshot.n_tokens;
                            res->n_bytes  = nwrite;
                            res->t_ms     = t_save_ms;
                            publication.commit();
                            queue_results.send(std::move(res));
                        } catch (const std::bad_alloc &) {
                            send_error(task, "Unable to save slot: adaptive snapshot allocation failed", ERROR_TYPE_SERVER);
                        } catch (const std::exception & err) {
                            send_error(task, std::string("Unable to save slot: ") + err.what(), ERROR_TYPE_SERVER);
                        }
                        break;
                    }

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);

                    // [TAG_SLOT_SAVE_ALIGNED] A memory that can only drop whole sequences cannot
                    // trim a generation tail on restore (hybrid/recurrent models report
                    // n_rs_seq == 0), so a state that ends on an unaligned boundary is only
                    // reusable by a request that repeats it in full: a shorter one needs a suffix
                    // removal the memory cannot perform, and pays a full cold re-prefill. Roll the
                    // slot back to the newest aligned prompt checkpoint so the file ends exactly
                    // on a reuse boundary that any request sharing that prefix can pick up.
                    //
                    // The rollback is NOT undone: a partial-only checkpoint is a rollback anchor,
                    // not a copy of the KV cells, so the live tail cannot be put back once it is
                    // dropped. The slot therefore keeps the aligned prefix and re-prefills the
                    // tail (< 1 reuse group per checkpoint interval) on the next request, which is
                    // orders of magnitude cheaper than the cold re-prefill it prevents.
                    //
                    // A memory that can trim a suffix by itself loses nothing on restore, so it
                    // keeps saving the exact live state. The same is required when a draft or
                    // speculative state exists: restoring only the target checkpoint would pair
                    // an older target with the live draft, both in the slot and in the file.
                    size_t n_saved_tokens = slot->prompt.tokens.size();
                    if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                            !slot->can_speculate() && !slot->draft_owns_state &&
                            !llama_remote_native_kvarn_transient_active(ctx_tgt)) {
                        const auto save_ckpt = server_prompt_save_aligned_checkpoint(
                                slot->prompt.checkpoints, (int64_t) n_saved_tokens, prompt_reuse_alignment());
                        if (save_ckpt) {
                            adopt_checkpoint_owner(ctx_tgt, slot->id, slot->position_split_p > 0, false, *save_ckpt, "slot save target");
                        }
                        if (save_ckpt && save_ckpt->restore_tgt(ctx_tgt, slot->id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                            SLT_INF(*slot, "saving aligned prompt state (%d tokens) instead of the full slot state (%zu tokens)\n",
                                    (int) save_ckpt->n_tokens, n_saved_tokens);
                            n_saved_tokens = (size_t) save_ckpt->n_tokens;
                            slot->prompt.tokens.keep_first(n_saved_tokens);
                            packed = slot->prompt.tokens.serialize();

                            // the slot no longer holds the state those logits were sampled from
                            slot->logits_last.clear();
                            slot->logits_last_n_tokens = -1;
                        }
                    }

                    const auto pos_tgt_eval = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
                    if (pos_tgt_eval >= 0) {
                        const size_t evaluated = slot->prompt.tokens.size_up_to_pos(pos_tgt_eval + 1);
                        if (evaluated > 0 && n_saved_tokens > evaluated) {
                            SLT_INF(*slot, "saving evaluated prompt state (%zu tokens) instead of un-evaluated slot tokens (%zu tokens)\n",
                                    evaluated, n_saved_tokens);
                            n_saved_tokens = evaluated;
                            slot->prompt.tokens.keep_first(n_saved_tokens);
                            packed = slot->prompt.tokens.serialize();
                        }
                    }

                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));

                    if (nwrite == 0) {
                        remove_rejected_new_slot();
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    // persist this slot's last-token logits as a sidecar (FULL/recurrent
                    // only). Best-effort - a missing/failed sidecar simply disables the regenerate
                    // fast-path for this snapshot. NOT folded into res->n_bytes (that contract stays
                    // "state-file bytes only").
                    //
                    // CRITICAL consistency guard: only write the sidecar when the captured logits
                    // provably belong to the EXACT state being saved, i.e. logits_last_n_tokens ==
                    // token_count. This blocks every stale-logits path (restore-then-save with no
                    // intervening decode; a spec-decode step that skipped the capture; a distribution
                    // left over from a prior task on this slot object) from persisting a sidecar that
                    // does not match the saved state - which would otherwise emit a wrong first token
                    // on a later regenerate with nothing to catch it.
                    const int32_t n_slot_tokens = (int32_t) n_saved_tokens;
                    std::error_code sidecar_ec;
                    std::filesystem::remove(slot_logits_sidecar_path(filepath), sidecar_ec);
                    if (nwrite > 0 && (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                                       ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS)) {
                        if (slot->logits_last_n_tokens == n_slot_tokens && !slot->logits_last.empty()) {
                            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                            const size_t nwrite_logits =
                                slot_logits_write(filepath, slot->logits_last, nv, (uint32_t) n_slot_tokens);
                            if (nwrite_logits == 0) {
                                SLT_WRN(*slot, "%s", "failed to write logits sidecar; regenerate fast-path disabled for this snapshot\n");
                            }
                        } else {
                            SLT_DBG(*slot, "no matching captured logits for this state (stamp=%d, token_count=%d); sidecar omitted\n",
                                    slot->logits_last_n_tokens, n_slot_tokens);
                        }
                    }

                    // [TAG_SLOT_SAVE_CHECKPOINTS] Persist the genuine in-RAM context checkpoints
                    // next to the state file so a later restore can rewind like the live slot
                    // instead of synthesizing an anchor whose payload equals the restored live
                    // state (which a recurrent child cannot rewind). Best-effort: a failed write
                    // simply leaves the fallback for the next restore.
                    const std::string ckpt_sidecar = slot_checkpoints_sidecar_path(filepath);
                    std::error_code ckpt_ec;
                    std::filesystem::remove(ckpt_sidecar, ckpt_ec);
                    if (nwrite > 0 && (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                                       ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS)) {
                        std::vector<adaptive_slot_checkpoint_blob> ckpt_blobs;
                        std::vector<uint64_t> ckpt_epochs;
                        const auto pos_tgt = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
                        const int64_t evaluated = pos_tgt >= 0
                                ? (int64_t) slot->prompt.tokens.size_up_to_pos(pos_tgt + 1) : 0;
                        for (const auto & checkpoint : slot->prompt.checkpoints) {
                            if (!checkpoint || checkpoint->data_tgt.empty()) {
                                continue;
                            }
                            ckpt_blobs.push_back(adaptive_slot_capture_checkpoint(
                                    *checkpoint, ctx_dft, evaluated, pos_tgt));
                            ckpt_epochs.push_back(checkpoint->owner_epoch != 0
                                    ? checkpoint->owner_epoch
                                    : llama_kvarn_state_owner_epoch_seq(ctx_tgt, slot->id));
                        }
                        if (!ckpt_blobs.empty()) {
                            if (slot_checkpoints_write(ckpt_sidecar, ckpt_blobs, ckpt_epochs,
                                    llama_kvarn_state_owner_epoch_seq(ctx_tgt, slot->id),
                                    llama_kvarn_state_owner_id_seq(ctx_tgt, slot->id))) {
                                SLT_INF(*slot, "persisted %zu context checkpoint(s) alongside the slot state\n",
                                        ckpt_blobs.size());
                            } else {
                                std::filesystem::remove(ckpt_sidecar, ckpt_ec);
                                SLT_WRN(*slot, "%s", "failed to persist context checkpoints; restore falls back to a synthesized anchor\n");
                            }
                        }
                    }

                    // Finish every required write before quota admission or
                    // retention can remove any older snapshot. The checkpoint
                    // appendix is part of the state file and must be counted.
                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        remove_rejected_new_slot();
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        remove_rejected_new_slot();
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    // Enforce the bounded store over the complete state and
                    // sidecars, including the appended checkpoints.
                    if (nwrite > 0 &&
                        (params_base.slot_save_max_count > 0 || params_base.slot_save_max_bytes > 0)) {
                        bool oversized = false;
                        slot_save_enforce_limits(slot_store,
                                                 params_base.slot_save_max_count,
                                                 params_base.slot_save_max_bytes,
                                                 filepath, oversized, &legacy_store);
                        if (oversized) {
                            remove_rejected_new_slot();
                            send_error(task,
                                       "slot snapshot exceeds --slot-save-max-mb; save rejected",
                                       ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }
                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = n_saved_tokens;
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    publication.commit();
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->prompt_cleanup_failed) {
                        send_error(task, "slot memory cleanup failed; context must be recreated", ERROR_TYPE_SERVER);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.slot_action.native_stream) {
                        restore_native_stream_slot(task, *slot);
                        break;
                    }

                    if (task.slot_action.route_target_no_mtp ||
                            (task.slot_action.route_state_reuse && auto_cache_enabled())) {
                        route_slot_state(task, *slot, false);
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    if (common_context_is_adaptive(params_base)) {
                        const common_context_profile old_profile = active_context_profile;
                        bool mutation_started = false;
                        std::optional<adaptive_slot_snapshot_blob> previous_snapshot;

                        auto rollback = [&]() -> bool {
                            if (!mutation_started) {
                                return true;
                            }
                            if (active_context_profile != old_profile && !switch_adaptive_context(old_profile)) {
                                return false;
                            }
                            if (adaptive_context_unavailable || !ctx_tgt) {
                                return false;
                            }
                            slot = get_slot_by_id(id_slot);
                            if (!slot) {
                                return false;
                            }
                            if (!previous_snapshot) {
                                return slot->prompt_clear();
                            }
                            std::string rollback_error;
                            if (!adaptive_slot_restore(*previous_snapshot, *slot, ctx_tgt, ctx_dft,
                                    spec.get(), rollback_error)) {
                                SRV_ERR("adaptive slot rollback failed: %s\n", rollback_error.c_str());
                                return false;
                            }
                            return true;
                        };

                        auto fail_restore = [&](const std::string & reason, error_type type) {
                            if (!rollback()) {
                                enter_adaptive_unavailable();
                                send_error(task,
                                    "Unable to restore slot: " + reason + "; adaptive context is unavailable after rollback failure",
                                    ERROR_TYPE_UNAVAILABLE);
                                return;
                            }
                            send_error(task, "Unable to restore slot: " + reason, type);
                        };
                        adaptive_slot_cache_reservation reservation;
                        try {
                            if (!adaptive_model_identity) {
                                throw std::runtime_error("adaptive model identity is unavailable");
                            }

                            const size_t max_file_bytes = adaptive_slot_max_file_bytes(
                                *slot, ctx_tgt, ctx_dft, params_base.ctx_size_mtp_short, params_base.ctx_size_mtp,
                                adaptive_max_ctx(), params_base.cache_ram_mib, params_base.n_ctx_checkpoints);
                            if (!reservation.acquire(prompt_cache.get(), adaptive_slot_working_bytes(max_file_bytes))) {
                                throw std::runtime_error("adaptive slot snapshot exceeds the global RAM cache budget");
                            }
                            const auto file = adaptive_slot_read_file(filepath, max_file_bytes);
                            const auto snapshot = adaptive_slot_decode(file,
                                params_base.n_ctx_checkpoints > 0 ? (size_t) params_base.n_ctx_checkpoints : 0,
                                max_file_bytes);
                            if (snapshot.model_fingerprint.empty() ||
                                    snapshot.model_fingerprint != adaptive_model_identity->fingerprint()) {
                                throw std::runtime_error("adaptive slot snapshot model identity differs");
                            }
                            if (snapshot.ctx_size_mtp != params_base.ctx_size_mtp ||
                                    snapshot.mtp_max_tokens != params_base.mtp_max_tokens ||
                                    snapshot.long_ctx != adaptive_long_ctx) {
                                throw std::runtime_error("adaptive slot snapshot context limits differ");
                            }
                            const int raw_ctx = snapshot.profile == COMMON_CONTEXT_PROFILE_MTP_SHORT
                                ? params_base.ctx_size_mtp_short
                                : (snapshot.profile == COMMON_CONTEXT_PROFILE_MTP ? params_base.ctx_size_mtp
                                : (snapshot.profile == COMMON_CONTEXT_PROFILE_XLONG ? params_base.ctx_size_xlong
                                : (snapshot.profile == COMMON_CONTEXT_PROFILE_XXLONG ? params_base.ctx_size_xxlong
                                : (snapshot.profile == COMMON_CONTEXT_PROFILE_XXXLONG ? params_base.ctx_size_xxxlong : adaptive_long_ctx))));
                            const int padded_ctx = GGML_PAD(raw_ctx, 256);
                            int expected_ctx = std::min(padded_ctx, llama_model_n_ctx_train(model_tgt));
                            if (params_base.kv_unified_per_slot > 0) {
                                expected_ctx = std::min(expected_ctx, params_base.kv_unified_per_slot);
                            }
                            if (snapshot.active_ctx != expected_ctx) {
                                throw std::runtime_error("adaptive slot snapshot active context differs");
                            }

                            if (!slot->prompt.tokens.empty()) {
                                previous_snapshot = adaptive_slot_capture(
                                    *slot, ctx_tgt, ctx_dft, spec.get(), *adaptive_model_identity,
                                    old_profile, params_base.ctx_size_mtp, params_base.mtp_max_tokens,
                                    adaptive_long_ctx, max_file_bytes, true);
                            }

                            if (adaptive_media_mode || snapshot.profile != (uint32_t) active_context_profile) {
                                mutation_started = true;
                                if (!switch_adaptive_context((common_context_profile) snapshot.profile)) {
                                    throw std::runtime_error("adaptive context profile transition failed");
                                }
                                // The transition rebinds every slot to the new context.
                                slot = get_slot_by_id(id_slot);
                                if (!slot) {
                                    throw std::runtime_error("adaptive slot disappeared during profile transition");
                                }
                            }

                            mutation_started = true;
                            std::string restore_error;
                            if (!adaptive_slot_restore(snapshot, *slot, ctx_tgt, ctx_dft, spec.get(), restore_error)) {
                                throw std::runtime_error(restore_error);
                            }

                            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                            if (slot_logits_read(filepath, nv, (uint32_t) slot->prompt.tokens.size(), slot->restored_logits)) {
                                SLT_INF(*slot, "loaded adaptive logits sidecar (%d vocab, %zu tokens) - regenerate fast-path armed\n",
                                        nv, slot->prompt.tokens.size());
                                slot->logits_last = slot->restored_logits;
                                slot->logits_last_n_tokens = (int32_t) slot->prompt.tokens.size();
                            }

                            const int64_t t_end = ggml_time_us();
                            const double t_restore_ms = (t_end - t_start) / 1000.0;
                            auto res = std::make_unique<server_task_result_slot_save_load>();
                            res->id       = task.id;
                            res->id_slot  = id_slot;
                            res->filename = filename;
                            res->is_save  = false;
                            res->n_tokens = snapshot.n_tokens;
                            res->n_bytes  = file.size();
                            res->t_ms     = t_restore_ms;
                            queue_results.send(std::move(res));
                        } catch (const std::bad_alloc &) {
                            fail_restore("adaptive snapshot allocation failed", ERROR_TYPE_INVALID_REQUEST);
                        } catch (const std::exception & err) {
                            fail_restore(err.what(), ERROR_TYPE_INVALID_REQUEST);
                        }
                        break;
                    }

                    size_t nread = 0;
                    size_t nread_ckpt = 0;
                    size_t nread_dft = 0;
                    try {
                        size_t n_packed = 0;
                        if (!llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed)) {
                            throw std::runtime_error("Invalid slot save file");
                        }
                        llama_tokens packed(std::max<size_t>(1, n_packed));
                        using memory_plan_ptr = std::unique_ptr<llama_state_seq_restore_plan,
                                decltype(&llama_state_seq_restore_plan_free)>;
                        using spec_plan_ptr = std::unique_ptr<common_speculative_state_restore_plan,
                                decltype(&common_speculative_state_restore_plan_free)>;
                        memory_plan_ptr target_plan(llama_state_seq_prepare_file(
                                ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed, &nread),
                                llama_state_seq_restore_plan_free);
                        if (!target_plan) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);
                        server_prompt restored;
                        restored.tokens = server_tokens::deserialize(packed, mctx != nullptr);
                        if (restored.tokens.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }
                        if (!restored.tokens.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }
                        nread_ckpt = load_slot_checkpoints(filepath, nread, restored);
                        server_prompt_data data;
                        adaptive_slot_cache_reservation draft_reservation;
                        nread_dft = read_slot_draft(filepath, nread + nread_ckpt, data, draft_reservation);
                        if (!slot->draft_owns_state && !data.drft.empty()) {
                            throw std::runtime_error("Slot file requires an owned draft cache");
                        }
                        memory_plan_ptr draft_plan(nullptr, llama_state_seq_restore_plan_free);
                        spec_plan_ptr spec_plan(nullptr, common_speculative_state_restore_plan_free);
                        const bool restore_draft = slot->draft_owns_state && !data.drft.empty();
                        const server_prompt_restore_transaction_io io {
                            true, restore_draft, true,
                            [&](server_prompt_state_kind kind, server_prompt_state_view state) {
                                if (kind == SERVER_PROMPT_STATE_MAIN) {
                                    return target_plan != nullptr;
                                }
                                if (kind == SERVER_PROMPT_STATE_DRAFT) {
                                    draft_plan.reset(llama_state_seq_prepare_data_ext(
                                            ctx_dft, state.data, state.size, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE));
                                    return draft_plan != nullptr;
                                }
                                spec_plan.reset(common_speculative_prepare_state(spec.get(), slot->id, state.data, state.size));
                                return spec_plan != nullptr;
                            },
                            [&](server_prompt_state_kind kind) {
                                if (kind == SERVER_PROMPT_STATE_SPECULATIVE) {
                                    common_speculative_state_restore_plan_commit(spec_plan.get());
                                } else if (kind == SERVER_PROMPT_STATE_MAIN) {
                                    GGML_ASSERT(llama_state_seq_restore_plan_commit(target_plan.get()) == nread);
                                } else {
                                    GGML_ASSERT(llama_state_seq_restore_plan_commit(draft_plan.get()) == data.drft.size());
                                }
                            },
                        };
                        if (!server_prompt_restore_transaction(
                                    { nullptr, nread }, { data.drft.data(), data.drft.size() },
                                    { data.spec.data(), data.spec.size() }, io)) {
                            throw std::runtime_error("Incompatible draft or speculative state");
                        }
                        slot->prompt = std::move(restored);
                        if (slot->draft_owns_state && !restore_draft) {
                            // Old target-only files cannot supply a common draft epoch.
                            // Keep compatibility through an explicit full reevaluation.
                            if (!slot->prompt_clear()) {
                                throw std::runtime_error("failed to clear restored slot memory");
                            }
                            SLT_WRN(*slot, "%s", "legacy target-only slot state requires prompt reevaluation\n");
                        }
                    } catch (const std::exception & err) {
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // [PR-24003] Reconstruct a context checkpoint at the restored position so the
                    // prompt-cache reuse path can reuse this state on the next matching request.
                    // Hybrid/recurrent (and SWA) models cannot partially rewind their memory, so
                    // without a checkpoint the matcher forces a full re-prefill; other models do not
                    // need it. Gates restored-slot KV reuse on just_restored.
                    // [TAG_SLOT_SAVE_CHECKPOINTS] A genuine checkpoint persisted with the state is
                    // preferred; the synthesized fallback below carries the restored live state as
                    // payload and cannot rewind a recurrent child.
                    slot->just_restored = !slot->prompt.tokens.empty();
                    // Unmanaged MTP keeps the legacy draft catch-up path and
                    // does not support the resident-weight bootstrap API.
                    // Only managed target-only state needs that bootstrap.
                    slot->bootstrap_pending = slot->just_restored && slot->can_speculate() &&
                        llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt)).managed;
                    bool checkpoints_from_sidecar = false;
                    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                        if (!(checkpoints_from_sidecar = load_slot_checkpoints_from_sidecar(*slot, filepath)) &&
                                slot->prompt.checkpoints.empty() && !slot->prompt.tokens.empty()) {
                            const auto ckpt_pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot->id);
                            const auto ckpt_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
                            if (ckpt_pos_min >= 0 && params_base.n_ctx_checkpoints > 0) {
                                slot->prompt.checkpoints.clear();
                                create_checkpoint(*slot, 0, ckpt_pos_min, ckpt_pos_max);
                            }
                        }
                    }

                    // The restored state's freshly-sampled "running" distribution is unknown: the
                    // logits in `logits_last` (if any) belong to a PRIOR generation on this slot
                    // object, NOT to the restored state. Invalidate them so a subsequent SLOT_SAVE
                    // (e.g. a restore -> re-checkpoint with no intervening decode) cannot persist a
                    // stale, mismatched sidecar. (Belt-and-suspenders: the SLOT_SAVE stamp check
                    // already blocks this, since the stamp no longer equals the restored length.)
                    slot->logits_last.clear();
                    slot->logits_last_n_tokens = -1;

                    // Feature A/B: load the logits sidecar (if any) so an exact-prompt regenerate
                    // can emit the first token without re-decoding into the restored recurrent state.
                    // The token-count check binds the sidecar to exactly this restored state.
                    // On any failure restored_logits stays empty and Feature B falls back safely.
                    slot->restored_logits.clear();
                    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                        const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                        if (slot_logits_read(filepath, nv, (uint32_t) slot->prompt.tokens.size(), slot->restored_logits)) {
                            SLT_INF(*slot, "loaded logits sidecar (%d vocab, %zu tokens) - regenerate fast-path armed\n", nv, slot->prompt.tokens.size());
                        }
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    if (!slot->prompt_clear()) {
                        send_error(task, "failed to clear slot memory", ERROR_TYPE_SERVER);
                        break;
                    }

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                if (shared_remote_failed()) return;
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    if (shared_remote_failed()) slot.prompt_cleanup_failed = true;
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            if (shared_remote_failed()) return;
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                if (shared_remote_failed()) slot->prompt_cleanup_failed = true;
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    bool shared_remote_failed() const {
        return (ctx_tgt && llama_remote_attn_backend_failed(ctx_tgt)) ||
               (ctx_dft && llama_remote_attn_backend_failed(ctx_dft));
    }

    bool handle_shared_remote_failure() {
        if (!shared_remote_failed()) return false;
        if (prompt_cache) prompt_cache->native_context_invalidated = true;
        // The flags are set before abort so later queue/phase checks are
        // idempotent and released slots never try another remote clear.
        if (adaptive_context_unavailable && std::all_of(slots.begin(), slots.end(),
                [](const server_slot & slot) { return slot.prompt_cleanup_failed; })) return true;
        server_native_ram_invalidate_shared_context(slots, adaptive_context_unavailable,
                [&] { publish_adaptive_status(); },
                [&] { abort_all_slots("remote attention failure invalidated the shared context"); });
        return true;
    }

    bool handle_native_cache_invalidation() {
        if (!prompt_cache || !prompt_cache->native_context_invalidated) return false;
        server_native_ram_invalidate_shared_context(slots, adaptive_context_unavailable,
                [&] { publish_adaptive_status(); },
                [&] { abort_all_slots("native RAM cache invalidated the shared context"); });
        return true;
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    void update_gpu_power_phase() {
        if (!gpu_power.enabled()) {
            return;
        }

        server_gpu_power_phase_arbitrator arbitrator;
        for (const auto & slot : slots) {
            arbitrator.observe(server_gpu_power_slot_state_from_slot_state(slot.state));
        }
        // Avoid forcing AMD clocks while thresholded local Vulkan attention is
        // inactive. Match the configured capacity used by the placement gate.
        // The saved host survives apply_profile_params() clearing the live host.
        const auto & remote_attn_host = adaptive_remote_attn_host.empty()
            ? params_base.remote_attn_host : adaptive_remote_attn_host;
        const bool allow_amd_clocks = server_gpu_power_allow_amd_clocks(
            common_remote_attn_is_local_vulkan(remote_attn_host),
            params_base.remote_attn_min_ctx_size, ctx_tgt ? params_base.n_ctx : 0);
        gpu_power.update(arbitrator.phase(), allow_amd_clocks);
    }

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
        update_gpu_power_phase();

#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            if (!handle_shared_remote_failure()) abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }
        if (handle_shared_remote_failure()) return;

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            if (!handle_shared_remote_failure()) abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }
        if (handle_shared_remote_failure()) return;

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            bool inject_after_accept = false;
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool retry_cold = false;
                bool ok = decode(n_batch, off, retry_cold, inject_after_accept);
                if (handle_shared_remote_failure()) return;
                if (retry_cold) {
                    batch.clear();
                    return;
                }
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                if (!handle_shared_remote_failure()) abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off, inject_after_accept);
                if (handle_shared_remote_failure()) return;
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                if (!handle_shared_remote_failure()) abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            const bool ctx_full = params_base.ctx_shift
                ? (slot.prompt.n_tokens() + 1 >= slot.n_ctx)
                : (slot.prompt.n_tokens() >= slot.n_ctx);
            if (slot.state == SLOT_STATE_GENERATING && ctx_full) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                if (!slot.flush_dflash_features()) {
                    throw std::runtime_error("failed to flush DFlash features before context shift");
                }
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                if (!slot.mem.seq_rm(slot.id, n_keep, n_keep + n_discard)) {
                    SLT_ERR(slot, "context shift: failed to remove %d cells; aborting request\n", n_discard);
                    fail_slot(slot, "context shift failed to remove KV cells");
                    return;
                }
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        if (shared_remote_failed()) return;

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        // A target-only restore has no draft carry yet. Decode its first real
        // suffix alone so a rejected bootstrap can discard that decode and
        // cold-prefill only its owner without skipping post-decode for peers.
        server_slot * bootstrap_slot = nullptr;
        for (auto & slot : slots) {
            if (slot.bootstrap_pending && slot.is_processing()) {
                bootstrap_slot = &slot;
                break;
            }
        }

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (bootstrap_slot && &slot != bootstrap_slot) {
                return;
            }
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);
            if (getenv("GGML_MTP_PROF") && slot.mtp_cycle_start_us == 0) {
                slot.mtp_cycle_start_us = ggml_time_us();
                slot.mtp_cycle_anchor = slot.prompt.tokens.pos_next();
                ++slot.mtp_cycle_id;
                slot.mtp_cycle_passes = slot.mtp_cycle_nq = slot.mtp_cycle_proposed = slot.mtp_cycle_accepted = 0;
            }

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                int n_draft_max = slot.get_n_draft_max(params_base.ctx_shift);
                int adaptive_dflash_depth = -1;
                if (slot.uses_adaptive_dflash() && slot.adaptive_dm.dm_adaptive && !slot.spec_is_replay) {
                    const int base_n_max = slot.get_adaptive_base_n_max();
                    const int old_probe = slot.adaptive_dm.profit_scheduled_probe_depth;
                    n_draft_max = slot.adaptive_dm.schedule_profit_depth(base_n_max, n_draft_max);
                    const int probe = slot.adaptive_dm.profit_scheduled_probe_depth;
                    if (probe != old_probe) {
                        SLT_INF(slot, "adaptive draft-max profit probe: %d (held=%d)\n", probe, slot.adaptive_dm.adaptive_n_max);
                    }
                    const int planned = probe >= 0 ? probe : slot.adaptive_dm.adaptive_n_max;
                    adaptive_dflash_depth = planned;
                    // Avoid charging shortened context and request tails to the scheduled depth.
                    slot.adaptive_cycle_start_us = n_draft_max == planned ? ggml_time_us() : 0;
                    slot.adaptive_draft_ms = 0.0f;
                    slot.adaptive_requested_n_max = n_draft_max;
                    slot.adaptive_drafted_n = 0;
                }

                if (n_draft_max > 0) {
                    if (!slot.flush_dflash_features()) {
                        throw std::runtime_error("failed to catch up DFlash draft cache");
                    }
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));
                        slot.spec_ckpt.data_spec.clear();
                        common_speculative_get_state(spec.get(), slot.id, slot.spec_ckpt.data_spec);

                        if (use_ckpt_dft) {
                            const auto capture = slot.spec_ckpt.update_dft(
                                    ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                            if (!capture.ok()) {
                                SLT_WRN(slot, "failed to capture draft checkpoint (status = %d, bytes = %zu)\n",
                                        int(capture.status), capture.bytes);
                                slot.spec_ckpt.clear();
                                return;
                            }
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            // Image token counts can exceed their M-RoPE position span.
                            // Draft RoPE and verification must start at the same position.
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .dists    = */ &slot.spec_dists,
                            /* .temperature = */ slot.task->params.sampling.temp,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                            /* .p_min    = */ slot.p_min,
                            /* .dflash1_n_max = */ adaptive_dflash_depth,
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        if (shared_remote_failed()) return;

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            const int64_t t_draft_start = ggml_time_us();
            const int64_t trace_draft_start = dflash_trace_tick_us();
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
            if (shared_remote_failed()) return;
            dflash_trace("draft_call", trace_draft_start, dflash_trace_tick_us(), (int) drafting.size());
            const float shared_draft_ms = (ggml_time_us() - t_draft_start) / 1000.0f;
            if (dflash_shadow_trace_enabled()) {
                for (const auto * slot : drafting) {
                    const auto & dp = common_speculative_get_draft_params(spec.get(), slot->id);
                    dflash_shadow_trace({{"event", "draft"}, {"request", slot->task->id}, {"slot", slot->id},
                        {"pos0", dp.pos0}, {"anchor", dp.id_last}, {"proposed", slot->spec_draft},
                        {"start_us", t_draft_start}, {"done_us", ggml_time_us()},
                        {"cohort", drafting.size()}});
                }
            }
            size_t drafted_tokens_total = 0;
            for (const auto * slot : drafting) {
                drafted_tokens_total += slot->spec_draft.size();
            }
            if (getenv("GGML_MTP_PROF")) {
                fprintf(stderr, "MTPPHASE phase=draft us=%lld drafted=%zu\n",
                        (long long) (shared_draft_ms * 1000.0f), drafted_tokens_total);
            }
            for (auto * slot : drafting) {
                if (slot->adaptive_cycle_start_us > 0) {
                    slot->adaptive_drafted_n = (int) slot->spec_draft.size();
                    // Upstream drafts the cohort in one batched call. Attribute that
                    // shared wall time by actual drafted-token work so a shallow
                    // adaptive DFlash slot is not charged the same as a deep one.
                    slot->adaptive_draft_ms = drafted_tokens_total > 0
                        ? shared_draft_ms * (float) slot->spec_draft.size() / (float) drafted_tokens_total
                        : 0.0f;
                }
            }
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (slot.draft_owns_state) {
                if (use_ckpt_dft) {
                    if (!restore_checkpoint_transaction(
                                slot, ckpt, nullptr, ctx_dft,
                                false, true, false)) {
                        draft.clear();
                        common_speculative_shadow_cancel_primary(spec.get(), slot.id);
                        return;
                    }
                }

                auto * mem_dft = llama_get_memory(ctx_dft);
                // The checkpoint stores a token index; draft memory uses positions.
                const llama_pos rm_p0 = server_speculative_draft_rollback_p0(
                        slot.prompt.tokens.pos_next(ckpt.n_tokens), ckpt.pos_max);
                const server_speculative_draft_rollback_io rollback_io {
                    /*.plan =*/ [&](llama_pos p0, llama_pos p1,
                                     llama_pos & planned_p0, llama_pos & planned_p1) {
                        return llama_memory_seq_rm_plan(
                                mem_dft, slot.id, p0, p1, &planned_p0, &planned_p1);
                    },
                    /*.remove =*/ [&](llama_pos p0, llama_pos p1) {
                        return llama_memory_seq_rm(mem_dft, slot.id, p0, p1);
                    },
                };
                llama_pos applied_p0 = rm_p0;
                const auto rollback = server_speculative_draft_rollback(
                        rm_p0, rollback_io, applied_p0);
                if (rollback == SERVER_SPECULATIVE_DRAFT_ROLLBACK_FAILED) {
                    if (shared_remote_failed()) return;
                    GGML_ABORT("failed to remove draft sequence %d from %d\n", slot.id, rm_p0);
                }
                if (rollback == SERVER_SPECULATIVE_DRAFT_ROLLBACK_WIDENED) {
                    SLT_WRN(slot, "draft rollback widened: [%d, -1) -> [%d, -1)\n",
                            rm_p0, applied_p0);
                    draft.clear();
                    common_speculative_shadow_cancel_primary(spec.get(), slot.id);
                    return;
                }
                if (rollback == SERVER_SPECULATIVE_DRAFT_ROLLBACK_CLEARED) {
                    SLT_WRN(slot, "draft rollback from %d refused, draft sequence cleared\n", rm_p0);
                    draft.clear();
                    common_speculative_shadow_cancel_primary(spec.get(), slot.id);
                    return;
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt = server_speculative_rollback_requires_checkpoint(
                        ctx_tgt_seq_rm_type, common_context_seq_rm_max_rollback(ctx_tgt), draft.size());

                const bool use_ckpt_dft = slot.draft_owns_state && server_speculative_rollback_requires_checkpoint(
                        ctx_dft_seq_rm_type, common_context_seq_rm_max_rollback(ctx_dft), draft.size());

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    const auto capture = ckpt.update_tgt(
                            ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    if (!capture.ok()) {
                        SLT_WRN(slot, "failed to capture target speculative checkpoint (status = %d, bytes = %zu)\n",
                                int(capture.status), capture.bytes);
                        ckpt.clear();
                        draft.clear();
                        common_speculative_shadow_cancel_primary(spec.get(), slot.id);
                        return;
                    }

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    const auto capture = ckpt.update_dft(
                            ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    if (!capture.ok()) {
                        SLT_WRN(slot, "failed to capture draft speculative checkpoint (status = %d, bytes = %zu)\n",
                                int(capture.status), capture.bytes);
                        ckpt.clear();
                        draft.clear();
                        common_speculative_shadow_cancel_primary(spec.get(), slot.id);
                        return;
                    }
                }
            }
        });

        if (shared_remote_failed()) return;

        // update the batch with the sampled/drafted tokens
        const int64_t trace_batch_start = dflash_trace_tick_us();
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });
        dflash_trace("batch_from_sample", trace_batch_start, dflash_trace_tick_us(), (int) generating.size());

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);
        // The first real target suffix after a target-only snapshot must fit the
        // dense NextN output buffer. Restore the normal physical batch afterward.
        if (std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                    return slot.bootstrap_pending;
                })) {
            n_batch = std::min(n_batch, n_ubatch);
        }

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (bootstrap_slot && &slot != bootstrap_slot) {
                    return;
                }
                const int32_t slot_n_batch = slot.bootstrap_pending ? std::min(n_batch, n_ubatch) : n_batch;
                if (!add_ok || batch.size() >= slot_n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;
                    const bool prompt_just_started = slot.state == SLOT_STATE_STARTED;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);
                                slot.n_prompt_tokens_lcp = n_past;
                                if (n_past > 0 && slot.prompt_cache_source == "none") {
                                    slot.prompt_cache_source = "live";
                                }
                                slot.prompt_cache_reason = n_past > 0 ? "candidate" : "no_common_prefix";

                                SLT_TRC(slot, "adaptive cache common prefix=%d slot_tokens=%zu task_tokens=%zu bootstrap=%d\n",
                                        n_past, slot.prompt.tokens.size(), input_tokens.size(), slot.bootstrap_pending);

                                // ===== AUTO-RESTORE: cold/cross-process KV reuse from disk (opt-in) ==========
                                // If the in-memory match (n_past) is POOR and the disk index holds a snapshot
                                // whose persisted tokens are a verified, fingerprint-matching, longer prefix of
                                // this request, restore it INTO the slot and RECOMPUTE n_past so all downstream
                                // machinery runs unchanged - agnostic to HOW the tokens arrived. Gated on the
                                // PER-REQUEST has_media() (not the server-wide has_mtmd) so an --mmproj server
                                // still caches its text-only turns: a no-media prompt has no NULL placeholders,
                                // so get_text_tokens() equals the full token-id prefix and does not trip the
                                // get_tokens() media assertion; a turn carrying an image (and every turn
                                // after it) is skipped. auto_restore_into_slot byte-verifies tokens + fingerprint
                                // and falls back to a normal prefill on any mismatch/failure (invariants 2/3/4).
                                // media-prefix caching intentionally unsupported: token-ids cannot identify image content.
                                if (auto_cache_enabled()
                                        && !slot.bootstrap_cold_fallback
                                        && slot.task->need_sampling()        // generative only (not embed/rerank)
                                        && !input_tokens.has_media()         // no media in this request
                                        && slot.alora_invocation_start <= 0      // aLoRA caching bound (mirror below)
                                        && are_lora_equal(slot.lora, params_base.lora_adapters)) { // fp captures global LoRA (invariant 3)
                                    // get_text_tokens() (not get_tokens()): media-safe accessor that never asserts
                                    // under has_mtmd and, for this no-media prompt, equals the full token-id prefix.
                                    const llama_tokens req = input_tokens.get_text_tokens();
                                    std::string native_error;
                                    const bool allow_native = native_auto_restore_enabled() && prompt_cache &&
                                        slot.task->n_tokens_shared == 0 &&
                                        native_stream_eligible(*slot.task, slot, false, native_error, true);
                                    // Recurrent/hybrid state cannot rewind the live sequence: when the slot
                                    // must roll back (LCP short of its tokens, or the whole prompt matches and
                                    // a logits token is needed) the in-memory reuse is only the best checkpoint
                                    // at or below the LCP. Gate disk restores on that, not on the raw LCP, or a
                                    // resent prompt after a restored turn vetoes its own exact snapshot and
                                    // cold-prefills (same rule as server_prompt_cache::load usable_prefix).
                                    int n_keep_mem = n_past;
                                    if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                                            (n_past < (int) slot.prompt.n_tokens() ||
                                             (n_past == (int) req.size() && !slot.just_restored))) {
                                        n_keep_mem = 0;
                                        for (const auto & c : slot.prompt.checkpoints) {
                                            if (c->n_tokens > 0 && c->n_tokens <= n_past &&
                                                    c->n_tokens < (int64_t) req.size() && c->pos_max < n_past) {
                                                n_keep_mem = std::max(n_keep_mem, (int) c->n_tokens);
                                            }
                                        }
                                    }
                                    if (auto cand = auto_index_lookup(req, allow_native)) {
                                        // auto_restore_into_slot may CLEAR the slot
                                        // (KV seq + prompt.tokens) and then have do_slot_restore FAIL
                                        // (corrupt/short .bin, KV-capacity exceeded, racing LRU eviction
                                        // deleting the file mid-read). In that case the slot tokens are now
                                        // empty. We therefore RECOMPUTE n_past UNCONDITIONALLY after any
                                        // attempt - not only on success - so a cleared-but-failed restore
                                        // falls back to n_past=0 (clean cold prefill) instead of carrying a
                                        // stale n_keep_mem>0 into keep_first() on an empty token vector
                                        // (which would GGML_ASSERT/abort). The recompute is harmless on the
                                        // early-return-before-clear paths (margin/fp/verify rejects): those
                                        // leave prompt.tokens untouched, so the LCP is identical to before.
                                        server_native_slot::retry_local_after_preflight(*cand,
                                            [&](const auto_cache_entry & selected) {
                                                auto outcome = server_native_slot::automatic_restore_outcome::no_retry;
                                                (void) auto_restore_into_slot(slot, selected, req, n_keep_mem,
                                                    &outcome, selected.state_path != cand->state_path);
                                                return outcome;
                                            },
                                            [&](const std::string & excluded) {
                                                // The fallback is one local lookup only; never
                                                // select another native or the same pathname.
                                                return auto_index_lookup(req, false, &excluded);
                                            },
                                            [&]() {
                                                // Recheck empty slot/owner and peer qualification;
                                                // generic restore has its own no-eviction budget.
                                                std::string error;
                                                return native_stream_eligible(*slot.task, slot, false, error, true);
                                            });
                                        n_past = slot.prompt.tokens.get_common_prefix(input_tokens);
                                        slot.n_prompt_tokens_lcp = n_past;
                                    }
                                }
                                if (slot.prompt_cleanup_failed) {
                                    send_error(slot, "failed to clear slot memory", ERROR_TYPE_SERVER);
                                    slot.release();
                                    return;
                                }
                                // ===== end AUTO-RESTORE =====================================================
                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            if (!slot.mem.seq_rm(slot.id, head_p, head_c)) {
                                                SLT_ERR(slot, "%s", "context reuse: failed to move KV chunk; aborting request\n");
                                                fail_slot(slot, "context reuse failed to move KV chunk");
                                                return;
                                            }
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                                slot.n_prompt_tokens_lcp = 0;
                                slot.prompt_cache_source = "none";
                                slot.prompt_cache_reason = "disabled";
                                common_speculative_set_state(spec.get(), slot.id, {});
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            // ===== restore-continue (regenerate fast-path) ==============================
                            // A just-restored FULL/recurrent slot receiving the EXACT restored tokens (no
                            // suffix) cannot rewind its memory: the normal path would re-decode into the
                            // already-occupied sequence and crash (the pure-recurrent gate at the relaxed
                            // checkpoint predicate below is FALSE for this case, so just_restored would never
                            // be consumed and [TAG_PROMPT_LOGITS] would decrement n_past and re-decode into
                            // the occupied sequence). Detect that case here, BEFORE the n_past>0 guard, and:
                            //   - if we have the saved next-token logits: emit the first token with NO decode,
                            //     keeping the full restored state, then continue normal autoregression;
                            //   - otherwise: fall back to a SAFE clear-then-reprefill (never crash).
                            // Gated so it is unreachable for non-recurrent models, with-suffix requests,
                            // non-generative slots, and multimodal (already excluded by check_no_mtmd at
                            // save/restore). With-suffix restore reuse is left entirely to the unchanged
                            // relaxed-predicate path below.
                            // NOTE: cache_prompt==false sets n_past=0 above, so this gate (which
                            // requires n_past == task->n_tokens()) is naturally not entered for a
                            // no-cache request; that case safely takes the normal full-clear +
                            // reprefill path (common_context_seq_rm at [p0,-1) empties the restored
                            // sequence first), so regenerate degrades to a cold reprefill, never a crash.
                            // No `n_past < n_ctx` clause: the fast path emits with NO decode so it
                            // needs no free context slot; a full-n_ctx no-suffix restore is handled
                            // here rather than falling through to a zero-token-added crash window.
                            if (slot.just_restored &&
                                (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                                 ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) &&
                                slot.task->need_sampling() &&
                                slot.alora_invocation_start <= 0 &&
                                n_past == slot.task->n_tokens() &&
                                n_past == (int) slot.prompt.n_tokens()) {

                                if (!slot.restored_logits.empty() && !slot.can_speculate() &&
                                        (slot.task->params.sampling.n_probs == 0 || slot.task->params.post_sampling_probs)) {
                                    slot.just_restored = false; // one-shot consume (this path owns it)
                                    // --- fast path: emit first token from saved logits, no decode ---
                                    slot.stats.n_prompt_cached     = n_past; // entire prompt "reused"
                                    slot.stats.n_prompt_processed  = 0;      // prompt_n = 0 => observable reuse signal
                                    metrics.add_prompt_cached(n_past);

                                    // prime the sampler over the full restored prompt (penalties/grammar
                                    // history), exactly as the normal DONE_PROMPT transition (init_sampler) would.
                                    slot.stats.n_gen = 0;
                                    slot.init_sampler();

                                    slot.state   = SLOT_STATE_GENERATING;
                                    slot.i_batch = -1;

                                    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                                    const llama_token id = common_sampler_sample_from_logits(
                                            slot.smpl.get(), slot.restored_logits.data(), nv, /*grammar_first=*/false);
                                    slot.restored_logits.clear(); // consumed

                                    common_sampler_accept(slot.smpl.get(), id, true);

                                    // mirror the generation accounting from the normal sample path
                                    // (fork stores timings in slot.stats: t_prompt_last marks the end of
                                    // prompt processing - which here includes the disk restore -, then
                                    // t_gen_last marks the start of generation; the first token is free).
                                    slot.stats.n_gen = 1;
                                    if (slot.stats.is_set()) {
                                        slot.stats.update_prompt_last();
                                        slot.stats.update_gen_last();
                                    }

                                    if (slot.task->params.stream) {
                                        // mirror the normal prompt-start streaming signal exactly so a
                                        // return_progress client still gets its initial 0% progress event
                                        if (slot.task->params.return_progress) {
                                            send_partial_response(slot, {}, true);
                                        } else {
                                            // signal HTTP to send the headers (200 status)
                                            send_partial_response(slot, {}, false, true);
                                        }
                                    }

                                    completion_token_output result;
                                    result.tok  = id;
                                    // inline of the accept_special_token lambda (defined later in this method,
                                    // out of scope here): keep special tokens iff the server allows specials
                                    // or the request explicitly preserves this token.
                                    const bool keep_special =
                                        params_base.special ||
                                        slot.task->params.sampling.preserved_tokens.find(result.tok) !=
                                            slot.task->params.sampling.preserved_tokens.end();
                                    result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, keep_special);
                                    result.prob         = 1.0f;

                                    // First-token logprobs (n_probs>0): the post-sampling variant reads the
                                    // candidate set (cur_p), which common_sampler_sample_from_logits leaves
                                    // populated - so we can serve it exactly as the normal path does. The
                                    // pre-sampling variant reads raw ctx logits at a decode index we bypass
                                    // here; idx=-1 is passed but populate_token_probs() only uses idx in that
                                    // branch, so we restrict the call to post_sampling to stay correct.
                                    if (slot.task->params.sampling.n_probs > 0 && slot.task->params.post_sampling_probs) {
                                        populate_token_probs(slot, result, /*post_sampling=*/true, params_base.special, /*idx=*/-1);
                                    }

                                    const bool continue_generation = process_token(result, slot);
                                    if (!continue_generation) {
                                        slot.print_timings();
                                        send_final_response(slot);
                                        auto_save_on_completion(slot);
                                        slot.release();
                                    } else if (params_base.remote_attn_prefill == "migrate") {
                                        const int32_t handoff_status =
                                                llama_context_prefill_migration_handoff(ctx_tgt, true);
                                        SRV_INF("prefill-migrate restored-prompt handoff result=%d\n",
                                                handoff_status);
                                        if (handoff_status == LLAMA_PREFILL_MIGRATION_SCHEDULER_FAILED ||
                                                handoff_status == LLAMA_PREFILL_MIGRATION_ERROR) {
                                            send_error(slot, "prefill migration could not reserve a usable scheduler",
                                                    ERROR_TYPE_SERVER);
                                            slot.release();
                                            return;
                                        }
                                        if (handoff_status == LLAMA_PREFILL_MIGRATION_STATIC_REMOTE) {
                                            SRV_INF("%s", "restored prompt uses static remote placement for this profile\n");
                                        } else if (handoff_status == LLAMA_PREFILL_MIGRATION_OWNER_UNCHANGED) {
                                            SRV_WRN("%s", "could not move restored KVarN cache to Vulkan; continuing on its current owner\n");
                                        }
                                    }

                                    SLT_INF(slot, "%s", "restore-continue: emitted first token from saved logits (prompt_n=0)\n");
                                    // all prompt-batch building for this slot is skipped: the restored KV
                                    // already holds the full prompt and the first token was just emitted
                                    // (this code runs inside the iterate(slots) lambda of update_slots)
                                    return;
                                }

                                if (common_context_seq_rm_max_rollback(slot.ctx_tgt) == 0 &&
                                    slot.prompt.checkpoints.empty()) {
                                    // --- safe fallback: no valid sidecar and cannot rollback 1 token -> clear restored seq, then reprefill ---
                                    // FULL models without suffix rollback support full-sequence removal only; clearing first guarantees the
                                    // subsequent reprefill writes into an EMPTY sequence instead of re-decoding
                                    // into the already-occupied restored state (which is the crash being fixed).
                                    slot.just_restored = false;
                                    SLT_WRN(slot, "%s", "restore-continue: saved logits unavailable or incompatible and context cannot rollback; clearing restored state and re-prefilling\n");
                                    if (!slot.prompt_clear()) {
                                        send_error(slot, "failed to clear slot memory", ERROR_TYPE_SERVER);
                                        slot.release();
                                        return;
                                    }
                                    n_past   = 0;
                                    pos_next = 0; // mirror the do_reset path; keep the stale full-length value from leaking into the checkpoint-erase loop below
                                    // fall through to the normal guard below with an empty sequence (safe)
                                }
                                // Otherwise (context supports suffix rollback >= 1 or has checkpoints), fall through to normal
                                // prompt reuse where n_past-- decodes the last token, leaving slot.just_restored intact for downstream checkpoint search.
                            }
                            // ===== end restore-continue =================================================
                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                const llama_pos pos_eval = pos_next - (has_new_tokens ? 0 : 1);
                                const auto pos_min_thold = std::max(0, n_swa_reuse > 0 ? pos_eval - n_swa_reuse + 2 : pos_eval);
                                if (pos_min == -1) {
                                    SLT_WRN(slot,
                                            "lost live KV state with n_past = %d and prompt_tokens = %d; attempting owner-only full reprocess\n",
                                            n_past, (int) slot.prompt.tokens.size());
                                    const bool target_cleared = llama_memory_seq_rm(
                                            llama_get_memory(slot.ctx_tgt), slot.id, -1, -1);
                                    const bool draft_cleared = !slot.draft_owns_state || llama_memory_seq_rm(
                                            llama_get_memory(slot.ctx_dft), slot.id, -1, -1);
                                    if (!target_cleared || !draft_cleared) {
                                        SLT_ERR(slot,
                                                "failed to recover lost live KV state (target = %s, draft = %s)\n",
                                                target_cleared ? "cleared" : "refused",
                                                draft_cleared ? "cleared" : "refused");
                                        send_error(slot, "lost live KV state could not be recovered", ERROR_TYPE_SERVER);
                                        slot.release();
                                        return;
                                    }
                                    slot.prompt_reset_after_memory_clear();
                                    slot.stats = {};
                                    slot.state = SLOT_STATE_STARTED;
                                    return;
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                if (server_prompt_reuse_requires_checkpoint_search(uses_mtp(), pos_min, pos_min_thold)) {
                                    // search for a context checkpoint
                                    // reuse a tail checkpoint (e.g. restored from disk) when genuinely-new tokens follow,
                                    // which supply the required logits so the >=1-token guarantee still holds
                                    const bool slot_was_restored = slot.just_restored; slot.just_restored = false;
                                    const bool has_new_suffix = (size_t) slot.task->n_tokens() > (size_t) n_past;
                                    const auto it = std::find_if(
                                        slot.prompt.checkpoints.rbegin(),
                                        slot.prompt.checkpoints.rend(),
                                        [&](const auto & cur) {
                                            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
                                            SLT_TRC(slot, "checking checkpoint with [%d, %d] against %d...\n", cur->pos_min, cur->pos_max, pos_min_thold);
                                            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
                                            if (cur->pos_max > pos_next || (uses_mtp() && cur->n_tokens > n_past)) {
                                                return false;
                                            }
                                            // [PR-24003] reuse a tail checkpoint (e.g. restored from disk) when genuinely-new tokens follow,
                                            // which supply the required logits so the >=1-token guarantee still holds
                                            return prompt_reuse_boundary_is_stable(cur->n_tokens) &&
                                                    (cur->pos_min == 0 || cur->pos_min < pos_min_thold ||
                                                     (slot_was_restored && has_new_suffix && cur->pos_min == pos_min_thold));
                                        }
                                    );

                                    const bool no_checkpoint = it == slot.prompt.checkpoints.rend();
                                    bool do_reset = no_checkpoint;

                                    if (!do_reset) {
                                        // PARTIAL_ONLY leaves future attention KV present until suffix removal below.
                                        const auto & checkpoint = **it;
                                        adopt_checkpoint_owner(ctx_tgt, slot.id, slot.position_split_p > 0, false, checkpoint, "reuse target");
                                        do_reset = !checkpoint.restore_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        const auto draft_restore = do_reset ? common_checkpoint_restore::failed :
                                            checkpoint.restore_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        const bool bootstrap_needed = draft_restore == common_checkpoint_restore::missing_base;
                                        if (bootstrap_needed) {
                                            // Target-only checkpoint: the draft base is absent/stale, but the target
                                            // prefix was restored above. Reuse it instead of a cold-fallback re-prefill.
                                            // Managed MTP (resident weights) re-syncs the carry via the bootstrap API on
                                            // the next decode; unmanaged MTP (embedded head) keeps the legacy draft
                                            // catch-up path. Mirror what the RAM-cache / disk-restore paths do.
                                            const bool mtp_managed =
                                                llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt)).managed;
                                            if (spec) { common_speculative_set_state(spec.get(), slot.id, {}); }
                                            if (mtp_managed) {
                                                SLT_WRN(slot, "%s", "checkpoint requires MTP bootstrap; scheduling bootstrap from decoded suffix\n");
                                                slot.bootstrap_pending = slot.can_speculate();
                                            } else {
                                                SLT_WRN(slot, "%s", "target-only checkpoint restored; unmanaged MTP uses legacy draft catch-up\n");
                                            }
                                        }
                                        do_reset = do_reset || (!bootstrap_needed && draft_restore != common_checkpoint_restore::restored) ||
                                            (!bootstrap_needed && spec && !checkpoint.data_spec.empty() &&
                                             !common_speculative_set_state(spec.get(), slot.id, checkpoint.data_spec, checkpoint.pos_max));
                                        if (!do_reset) {
                                            if (checkpoint.data_spec.empty()) { common_speculative_set_state(spec.get(), slot.id, {}); }
                                            pos_next = std::min(pos_next, std::max(checkpoint.pos_min + 1, checkpoint.pos_max));
                                            n_past = std::min(slot.prompt.tokens.size_up_to_pos(pos_next), (size_t) checkpoint.n_tokens);
                                            SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n",
                                                    checkpoint.pos_min, checkpoint.pos_max, checkpoint.n_tokens, n_past, (float) checkpoint.size() / 1024 / 1024);
                                        } else {
                                            SLT_WRN(slot, "%s", "checkpoint restore failed; clearing target, draft and carry\n");
                                        }
                                    }

                                    if (do_reset) {
                                        if (slot_was_restored && no_checkpoint) {
                                            // A verified disk restore left the full saved state
                                            // resident in the KV cache, so the prefix [0, n_past)
                                            // is valid even though KVarN's tail-anchored
                                            // seq_pos_min made the checkpoint search believe the
                                            // prefix was missing. Keep the live prefix instead of
                                            // cold-fallback re-prefilling; the suffix removal
                                            // below trims the cells beyond the planned boundary.
                                            const bool preserve_mtp_carry = uses_mtp() &&
                                                llama_model_mtp_weights_get_info(llama_get_model(ctx_tgt)).managed &&
                                                has_new_suffix && n_past == slot.prompt.n_tokens() &&
                                                !slot.bootstrap_pending &&
                                                common_speculative_is_ready(spec.get(), slot.id, pos_next);
                                            if (preserve_mtp_carry) {
                                                // The first new token at pos_next needs the saved
                                                // hidden state at pos_next-1. A complete native
                                                // restore already supplied it; clearing it here
                                                // makes the first suffix batch fail. Readiness
                                                // checks the carry and target/draft positions.
                                                SLT_INF(slot, "restored full MTP prefix is ready; preserving carry at suffix position %d\n", pos_next);
                                            } else {
                                                SLT_WRN(slot, "restored prefix is resident in the KV cache; reusing n_past = %d without a checkpoint\n", n_past);
                                                common_speculative_set_state(spec.get(), slot.id, {});
                                            }
                                        } else {
                                            if (slot_was_restored) {
                                                SLT_WRN(slot, "%s", "target-only snapshot restore discarded; no valid MTP/checkpoint suffix was available, falling back to cold prefill\n");
                                            }
                                            bool retry_native_snapshot = false;
                                            if (!slot_was_restored && native_auto_restore_enabled() && prompt_cache &&
                                                    !slot.bootstrap_cold_fallback && slot.task->need_sampling() &&
                                                    slot.task->params.cache_prompt && !slot.task->is_stateless() &&
                                                    slot.task->n_tokens_shared == 0 && !input_tokens.has_media() &&
                                                    slot.alora_invocation_start <= 0 &&
                                                    are_lora_equal(slot.lora, params_base.lora_adapters)) {
                                                const auto candidate = auto_index_lookup(input_tokens.get_text_tokens(), true);
                                                retry_native_snapshot = candidate && candidate->native_candidate;
                                            }
                                            if (!slot.mem.seq_rm(slot.id, -1, -1)) {
                                                SLT_ERR(slot, "%s", "failed to clear memory before cold prefill; aborting request\n");
                                                fail_slot(slot, "failed to clear memory before cold prefill");
                                                return;
                                            }
                                            server_prompt_cache_commit_source(slot.prompt_cache_source, 0);
                                            common_speculative_set_state(spec.get(), slot.id, {});
                                            if (retry_native_snapshot) {
                                                slot.prompt_reset_after_memory_clear();
                                                std::string native_error;
                                                if (native_stream_eligible(*slot.task, slot, false, native_error, true)) {
                                                    SLT_INF(slot, "%s", "retrying prompt from a compatible native snapshot after clearing the live context\n");
                                                    slot.stats = {};
                                                    slot.state = SLOT_STATE_STARTED;
                                                    slot.i_batch = -1;
                                                    return;
                                                }
                                            }
                                            SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                    "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                            pos_next = 0;
                                            n_past = 0;
                                        }
                                    }
                                }
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (server_prompt_checkpoint_must_prune(
                                                uses_mtp(), cur.pos_max, cur.n_tokens, pos_next, n_prefix, n_past)) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        slot.n_prompt_tokens_planned = n_past;

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = 0;
                        slot.stats.n_prompt_processed = 0;
                        // The rollback below may reduce or discard this prefix. Defer
                        // accounting, including if an unsplittable task waits for a batch.
                        slot.prompt_cache_metrics_pending = true;

                        slot.prompt.tokens.keep_first(n_past);

                        const int32_t snapkv_prefill_end = slot.task->n_tokens();
                        if (getenv("LLAMA_SNAPKV_DEBUG")) {
                            fprintf(stderr, "SNAPKVDBG server_prefill_hint seq=%d expected_prefill_end=%d\n",
                                    slot.id, snapkv_prefill_end);
                        }
                        llama_set_snapkv_prefill_end(ctx_tgt, slot.id, snapkv_prefill_end);
                        llama_set_snapkv_prefill_end(ctx_dft, slot.id, snapkv_prefill_end);
                        slot.just_restored = false;
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    if (getenv("LLAMA_SEQRM_DBG")) {
                        SLT_WRN(slot, "SEQRMDBG pre-seq_rm task=%d seq=%d p0=%d prompt_size=%d "
                               "n_cache=%d n_lcp=%d just_started=%d state=%d\n",
                                slot.task ? slot.task->id : -1, slot.id, p0,
                                int(slot.prompt.tokens.size()), slot.n_prompt_tokens_cache,
                                slot.n_prompt_tokens_lcp, int(prompt_just_started), int(slot.state));
                    }

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    llama_pos planned_p0 = p0;
                    const auto normalize_p0 = [&](llama_pos value) {
                        return value > 0
                                ? slot.prompt.tokens.pos_next(slot.prompt.tokens.size_up_to_pos(value))
                                : value;
                    };
                    const auto seq_rm_result = slot.mem.seq_rm_suffix(
                            slot.id, p0, normalize_p0, planned_p0);
                    if (seq_rm_result == COMMON_MEMORY_SEQ_RM_MUTATION_FAILED) {
                        slot.prompt_cleanup_failed = true;
                        send_error(slot, "internal prompt-cache rollback failure", ERROR_TYPE_SERVER);
                        slot.release();
                        return;
                    }
                    if (seq_rm_result == COMMON_MEMORY_SEQ_RM_FULL_REPROCESS) {
                        const int32_t lexical_lcp = slot.n_prompt_tokens_lcp;
                        slot.prompt_reset_after_memory_clear();
                        slot.n_prompt_tokens_lcp = lexical_lcp;
                        slot.prompt_cache_reason = "suffix_removal_requires_reprocess";
                        if (!prompt_just_started) {
                            slot.stats = {};
                            slot.state = SLOT_STATE_STARTED;
                            return;
                        }
                    } else if (prompt_just_started) {
                        const size_t planned_n_past = slot.prompt.tokens.size_up_to_pos(planned_p0);
                        slot.n_prompt_tokens_planned = std::min(
                                slot.n_prompt_tokens_planned, int32_t(planned_n_past));
                        slot.n_prompt_tokens_cache = int32_t(planned_n_past);
                        slot.prompt.tokens.keep_first(planned_n_past);
                        for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                            if ((*it)->pos_max >= planned_p0) {
                                it = slot.prompt.checkpoints.erase(it);
                            } else {
                                ++it;
                            }
                        }
                    }
                    if (slot.prompt_cache_metrics_pending) {
                        // Count only the prefix retained after successful mutation.
                        // FULL_REPROCESS has already cleared the prompt; failed
                        // mutations return above without publishing a cache hit.
                        slot.stats.n_prompt_cached = slot.prompt.tokens.size_up_to_pos(planned_p0);
                        server_prompt_cache_commit_source(slot.prompt_cache_source, slot.stats.n_prompt_cached);
                        metrics.add_prompt_cached(slot.stats.n_prompt_cached);
                        slot.prompt_cache_metrics_pending = false;
                    }
                    if (slot.n_prompt_tokens_cache > 0) {
                        slot.prompt_cache_reason = "committed";
                    }

                    // Signal streaming clients only after rollback planning and
                    // mutation have completed, so an internal failure is still
                    // returned as an HTTP server error.
                    if (prompt_just_started && slot.task->params.stream) {
                        if (slot.task->params.return_progress) {
                            send_partial_response(slot, {}, true);
                        } else {
                            send_partial_response(slot, {}, false, true);
                        }
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;
                    const int32_t checkpoint_min_step = params_base.checkpoint_min_step;
                    const int32_t reuse_alignment = prompt_reuse_alignment();
                    const server_prompt_checkpoint_cadence checkpoint_cadence(
                            n_batch, n_ubatch, (int) llama_n_ubatch_physical(ctx_tgt), reuse_alignment);
                    const auto & spans = slot.task->params.message_spans;
                    // Structured chats already checkpoint user boundaries. Add
                    // periodic anchors only for raw/unstructured prompts, where
                    // no semantic edit boundary is available.
                    const int64_t checkpoint_interval =
                            (spans.spans.empty() && slot.task->params.cache_prompt && !slot.task->is_stateless()) ?
                            server_prompt_checkpoint_interval(
                                    slot.n_ctx, params_base.n_ctx_checkpoints, checkpoint_min_step,
                                    prompt_reuse_alignment()) : 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0 || uses_mtp());

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto last_user_pos = spans.last_user_message_pos();

                    // Divergence seam: checkpoint at the last stable boundary before the point where this
                    // prompt diverged from the previous one. Clients that place a per-turn varying block
                    // before a long stable tail (e.g. Claude Code system-reminders appended after the
                    // user text) otherwise only get user-message checkpoints, which can all sit past the
                    // divergence, so the next turn falls back to a much earlier checkpoint.
                    const int32_t divergence_seam = [&]() {
                        const int32_t seam = (slot.n_prompt_tokens_lcp / reuse_alignment) * reuse_alignment;
                        return seam >= (int32_t) n_ubatch && seam < slot.task->n_tokens() ? seam : 0;
                    }();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    const char * split_prefix_opt = std::getenv("LLAMA_SLOT_SAVE_SPLIT_PREFIX");
                    const bool prefix_checkpoint_eligible = split_prefix_opt &&
                            std::strcmp(split_prefix_opt, "1") == 0 && auto_cache_enabled() &&
                            adaptive_model_identity && !ctx_dft && slot.task->need_sampling() &&
                            slot.task->params.cache_prompt && !input_tokens.has_media() &&
                            !params_base.ctx_shift && slot.task->params.n_cache_reuse == 0 &&
                            are_lora_equal(slot.lora, params_base.lora_adapters) &&
                            llama_n_seq_max(ctx_tgt) == 1 &&
                            llama_remote_native_kvarn_enabled(ctx_tgt);

                    const int32_t eff_n_batch = slot.bootstrap_pending ? std::min(n_batch, n_ubatch) : n_batch;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < eff_n_batch) {
                        // Publish a complete local-only state before the first
                        // native overflow append. The split envelope remains
                        // truthful; the normal same-layout restore consumes it.
                        // Finish queued local work at P before saving it.
                        const auto prefix_action = server_prefix_checkpoint_policy::decide(
                                split_prefix_opt, prefix_checkpoint_eligible,
                                slot.position_split_p, slot.prompt.n_tokens(), batch.size() - n_tokens_prev,
                                slot.task->n_tokens(), auto_index_block(params_base.slot_save_block));
                        if (prefix_action == server_prefix_checkpoint_policy::action::finish_batch) {
                            break;
                        }
                        if (prefix_action == server_prefix_checkpoint_policy::action::save) {
                            llama_synchronize(ctx_tgt);
                            if (!llama_remote_native_kvarn_transient_active(ctx_tgt) &&
                                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) ==
                                        (llama_pos) slot.position_split_p - 1 &&
                                    slot.prompt.tokens.pos_next() == (llama_pos) slot.position_split_p) {
                                bool tokens_match = true;
                                for (int32_t i = 0; i < slot.prompt.n_tokens(); ++i) {
                                    if (slot.prompt.tokens[i] != input_tokens[i]) {
                                        tokens_match = false;
                                        break;
                                    }
                                }
                                if (!tokens_match) {
                                    SLT_WRN(slot, "%s", "split-prefix auto-save skipped: prompt tokens differ from request\n");
                                } else if (llama_memory_state_seq_can_save_ext(llama_get_memory(ctx_tgt), slot.id,
                                                LLAMA_STATE_SEQ_FLAGS_NONE)) {
                                    auto_save_slot_if_useful(slot, "split-prefix", true);
                                } else {
                                    SLT_WRN(slot, "%s", "split-prefix auto-save skipped: FULL sequence state is unavailable\n");
                                }
                            }
                        }
                        // Managed MTP's original-prompt disk hit needs a
                        // persisted state at N-1. If this slot already added
                        // prompt work to the current batch, finish that batch
                        // first; the next pass can save the evaluated prefix
                        // before adding the final token.
                        if (auto_cache_enabled() && ctx_dft && slot.can_speculate() &&
                                llama_model_mtp_weights_get_info(model_tgt).managed &&
                                slot.prompt.n_tokens() + 1 == slot.task->n_tokens() &&
                                batch.size() > n_tokens_prev) {
                            break;
                        }
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        if (auto_cache_enabled() && ctx_dft && slot.can_speculate() &&
                                llama_model_mtp_weights_get_info(model_tgt).managed &&
                                slot.prompt.n_tokens() + 1 == slot.task->n_tokens()) {
                            auto_save_prompt_prefix_checkpoint(slot);
                        }

                        if (!batch.add(slot.id,
                                cur_tok,
                                /* pos       = */ slot.prompt.tokens.pos_next(),
                                /* output    = */ slot.need_embd(),
                                /* is_prompt = */ true)) {
                            add_ok = false;
                            break;
                        }
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        // (standard/recurring caches); KVarN breaks at the group seam just before a user
                        // message instead, so the checkpoint boundary is a restorable full-descriptor position
                        if (do_checkpoint && reuse_alignment == 1 &&
                                slot.prompt.n_tokens() >= (int32_t) n_ubatch &&
                                spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + checkpoint_min_step) {
                                break;
                            }
                        }

                        if (do_checkpoint && divergence_seam > 0 && slot.prompt.n_tokens() == divergence_seam) {
                            break;
                        }

                        // Split long prompts at a budgeted cadence so the durable
                        // checkpoint set covers historical edits even without
                        // structured message spans.
                        if (do_checkpoint && checkpoint_interval > 0 &&
                                slot.prompt.n_tokens() % checkpoint_interval == 0) {
                            break;
                        }

                        // KVarN: break on the group seam that precedes a user message starting within the
                        // next group, so the following checkpoint boundary sits no more than one group
                        // before the message boundary and is a restorable full-descriptor position
                        if (do_checkpoint && reuse_alignment > 1 &&
                                slot.prompt.n_tokens() >= reuse_alignment &&
                                slot.prompt.n_tokens() % reuse_alignment == 0) {
                            const auto pos = slot.prompt.n_tokens();
                            const bool user_ahead = server_prompt_spans_has_user_start_in(spans, pos, pos + reuse_alignment);
                            const bool last_user_ahead = last_user_pos >= pos && last_user_pos < pos + reuse_alignment;

                            if (user_ahead && (last_user_ahead || slot.prompt.checkpoints.empty() ||
                                               pos > slot.prompt.checkpoints.back()->n_tokens + checkpoint_min_step)) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4 (non-MTP); MTP saves one token before the end so
                        //    repeated scoring replays the same final batch shape.
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            // Reduced physical ubatches retain their KVarN seam;
                            // otherwise use the ordinary logical-batch cadence.
                            bool should_break = false;
                            for (int offset : checkpoint_cadence.offsets) {
                                if ((offset == 1 && !uses_mtp()) || (offset == 4 && uses_mtp())) {
                                    continue;
                                }
                                const int n_last = checkpoint_cadence.n_last(offset);
                                const int32_t alignment = prompt_reuse_alignment();
                                const int64_t checkpoint_boundary = server_prompt_checkpoint_boundary(
                                        slot.task->n_tokens(), n_last, alignment);
                                if (checkpoint_boundary > 0 && slot.prompt.n_tokens() == checkpoint_boundary) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = checkpoint_cadence.near_end(
                            slot.task->n_tokens(), slot.prompt.n_tokens());

                    const bool is_user_start = reuse_alignment == 1 && spans.is_user_start(n_tokens_start);
                    // KVarN: this batch round starts at a group seam with a user message in the following
                    // group, so a checkpoint here sits just before that message boundary
                    const bool is_user_seam = reuse_alignment > 1 &&
                            n_tokens_start >= reuse_alignment &&
                            n_tokens_start % reuse_alignment == 0 &&
                            server_prompt_spans_has_user_start_in(spans, n_tokens_start, n_tokens_start + reuse_alignment);
                    const bool is_last_user_seam = is_user_seam &&
                            last_user_pos >= n_tokens_start && last_user_pos < n_tokens_start + reuse_alignment;
                    const bool is_last_user_message = n_tokens_start == last_user_pos;
                    const bool is_divergence_seam = divergence_seam > 0 && n_tokens_start == divergence_seam;
                    const bool is_periodic_checkpoint = checkpoint_interval > 0 &&
                            n_tokens_start > 0 && n_tokens_start % checkpoint_interval == 0;
                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message (standard caches), a group seam just before a user message (KVarN),
                        // a periodic anchor, or we are near the end of the prompt
                        if (!is_user_start && !is_user_seam && !is_periodic_checkpoint && !near_prompt_end && !is_divergence_seam) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;
                    do_checkpoint = do_checkpoint && n_tokens_cur > 0;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    // or the KVarN seam just before it
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end || is_last_user_seam || is_divergence_seam ||
                            n_tokens_start >= slot.prompt.checkpoints.back()->n_tokens + checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        if (is_divergence_seam) {
                            SLT_INF(slot, "divergence-seam checkpoint at n_tokens = %d (lcp = %d)\n",
                                    divergence_seam, slot.n_prompt_tokens_lcp);
                        }
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // retry_cold asks the caller to discard this decoded batch and re-prefill the task.
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off, bool & retry_cold, bool & inject_after_accept) {
        retry_cold = false;
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        if (params_base.remote_attn_prefill == "migrate") {
            const bool prompt_batch = std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                return slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT;
            });
            if (prompt_batch) {
                const int32_t handoff_status = llama_context_prefill_migration_handoff(ctx_tgt, false);
                if (handoff_status == LLAMA_PREFILL_MIGRATION_SCHEDULER_FAILED ||
                        handoff_status == LLAMA_PREFILL_MIGRATION_ERROR) {
                    throw std::runtime_error("KVarN handoff could not reserve a usable graph scheduler");
                }
                if (handoff_status == LLAMA_PREFILL_MIGRATION_STATIC_REMOTE) {
                    SRV_DBG("%s", "prefill uses static remote placement for this profile\n");
                } else if (handoff_status == LLAMA_PREFILL_MIGRATION_OWNER_UNCHANGED) {
                    SRV_WRN("%s", "could not move KVarN cache to CUDA; prefill will use its current owner\n");
                }
            }
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        // Reserve the last feature-buffer rows only while this one text slot
        // decodes one token per batch. Every other batch flushes before it can
        // overwrite those rows. Device row indices are local to the last decode.
        server_slot * deferred = slots.size() == 1 ? &slots.front() : nullptr;
        const bool can_defer = deferred && !mctx && off == 0 && batch.size() == batch.view.size() &&
            batch.view.has_token() && !batch.view.has_embd() &&
            deferred->state == SLOT_STATE_GENERATING && deferred->adaptive_dm.dm_adaptive &&
            deferred->uses_adaptive_dflash() && common_speculative_dflash_can_defer(spec.get());
        const bool defer_off = can_defer && batch.view.size() == 1 && deferred->spec_draft.empty() &&
            deferred->adaptive_requested_n_max == 0 && llama_n_batch(ctx_tgt) > server_slot::dflash_deferred_rows_max &&
            llama_n_ubatch(ctx_dft) >= server_slot::dflash_deferred_rows_max;
        static const bool use_compact_greedy = std::getenv("LLAMA_DFLASH_GREEDY_CPU") == nullptr;
        const bool compact_greedy = use_compact_greedy && can_defer && !deferred->spec_is_replay &&
            !deferred->spec_draft.empty() && (size_t) batch.view.size() == deferred->spec_draft.size() + 1 &&
            common_speculative_get_synth_probs(spec.get()).empty() &&
            common_sampler_can_verify_greedily(*deferred->smpl);
        const llama_pos deferred_pos = defer_off ? batch.view.tokens.front().pos[0] : -1;
        if (deferred && (!defer_off || (deferred->dflash_deferred_rows > 0 &&
                deferred_pos != deferred->dflash_deferred_first_pos + deferred->dflash_deferred_rows)) &&
                !deferred->flush_dflash_features()) {
            throw std::runtime_error("failed to flush DFlash features before target decode");
        }

        // The normal decode yields to the queue for metrics while running and synchronizing.
        int ret = 0;
        bool processed_spec = false;
        // timing uses the sync that is already performed right below - no extra sync is added
        const bool    prof_mtp = getenv("GGML_MTP_PROF") != nullptr;
        const int64_t prof_t0  = prof_mtp ? ggml_time_us() : 0;
        const int64_t trace_decode_start = dflash_trace_tick_us();
        maybe_start_rkva_ahead();
        const bool device_prefill = slots.size() == 1 && !slots[0].bootstrap_pending &&
                (slots[0].state == SLOT_STATE_PROCESSING_PROMPT || slots[0].state == SLOT_STATE_DONE_PROMPT) &&
                common_speculative_prepare_dflash2_prefill(spec.get(), batch.view);
        struct dflash2_capture_guard {
            llama_context * target;
            ~dflash2_capture_guard() { finish(); }

            void finish() {
                if (target) {
                    llama_finish_dflash2_prefill_capture(target);
                    target = nullptr;
                }
            }
        } capture_guard { device_prefill ? ctx_tgt : nullptr };

        queue_tasks.yield_to_queue([&]() {
            if (ggml_remote_attn_trace_enabled()) {
                uint64_t request_id = 0;
                for (const auto & slot : slots) {
                    if (!slot.is_processing() || !slot.task) continue;
                    const uint64_t id = uint64_t(slot.task->id);
                    if (request_id && request_id != id) { request_id = UINT64_MAX; break; }
                    request_id = id;
                }
                ggml_remote_attn_trace_request(request_id);
            }
            ggml_remote_attn_trace_scope rkva_decode("server_decode");
            rkva_decode.event.flags = 0x40000000u;
            rkva_decode.event.nq = uint32_t(batch.view.size());
            const int64_t trace_compute_start = dflash_trace_tick_us();
            ret = compact_greedy ?
                llama_decode_compact_greedy(ctx_tgt, batch.view.get()) :
                llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            const int64_t trace_compute_done = dflash_trace_tick_us();
            dflash_trace("target_submit", trace_compute_start, trace_compute_done, batch.view.size());
            if (ret == 0) {
                if (defer_off) {
                    const int32_t row = (int32_t) llama_n_batch(ctx_tgt) - server_slot::dflash_deferred_rows_max +
                        deferred->dflash_deferred_rows;
                    processed_spec = llama_copy_layer_input_row(ctx_tgt, 0, row);
                }
                // Server KV/state and speculative scheduling inspect this memory
                // immediately after decode, including prompt-only sub-batches.
                ggml_remote_attn_trace_scope rkva_sync("server_sync");
                llama_synchronize(ctx_tgt);

                dflash_trace("target_sync", trace_compute_done, dflash_trace_tick_us(), batch.view.size());
            }
        });
        dflash_trace("target_decode_total", trace_decode_start, dflash_trace_tick_us(), batch.view.size());
        if (prof_mtp && ret == 0) {
            fprintf(stderr, "MTPTGT n_tokens=%d us=%lld\n",
                    batch.view.size(), (long long) (ggml_time_us() - prof_t0));
        }

        if (ret != 0) {
            if (n_batch == 1 && ret == 1) {
                GGML_ASSERT(batch.view.size() == 1);
                const std::string err = "Unable to allocate KV cache for this request.";
                const auto & token = batch.view.tokens[0];
                std::vector<llama_seq_id> owners { token.seq_id };
                owners.insert(owners.end(), token.seq_ids_extra.begin(), token.seq_ids_extra.end());
                for (const llama_seq_id owner : owners) {
                    for (auto & slot : slots) {
                        if (!slot.is_processing() || slot.id != owner) {
                            continue;
                        }
                        SLT_ERR(slot, "%s off = %d, n_batch = %d, ret = %d\n",
                                err.c_str(), off, n_batch, ret);
                        send_error(slot, err, ERROR_TYPE_SERVER);
                        const bool target_cleared = llama_memory_seq_rm(
                                llama_get_memory(slot.ctx_tgt), slot.id, -1, -1);
                        const bool draft_cleared = !slot.draft_owns_state || llama_memory_seq_rm(
                                llama_get_memory(slot.ctx_dft), slot.id, -1, -1);
                        if (target_cleared && draft_cleared) {
                            slot.prompt_reset_after_memory_clear();
                        } else {
                            SLT_ERR(slot,
                                    "failed to clear owner after KV allocation refusal (target = %s, draft = %s)\n",
                                    target_cleared ? "cleared" : "refused",
                                    draft_cleared ? "cleared" : "refused");
                        }
                        slot.release();
                    }
                }
                return true;
            }

            std::string err;

            if (ret == -1) {
                err = "Invalid input batch.";
            }

            if (ret < -1) {
                // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                err = "Compute error.";
            }

            // TODO: handle ret == 2 (abort) when we start aborting

            if (err.empty() && !try_clear_idle_slots()) {
                const int32_t n_batch_next = n_batch / 2;
                for (const auto & slot : slots) {
                    if (!slot.spec_i_batch.empty() &&
                            slot.spec_i_batch.front() >= off &&
                            slot.spec_i_batch.front() < off + n_batch_next &&
                            slot.spec_i_batch.back() >= off + n_batch_next) {
                        err = "Context size has been exceeded.";
                        break;
                    }
                }
                n_batch = n_batch_next;
            }

            if (!err.empty()) {
                SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                for (auto & slot : slots) {
                    if (slot.is_processing()) {
                        send_error(slot, err);
                        slot.release();

                        // note: it's complicated to keep track of how much of the current batch has been
                        //       processed before the error occurred, so we simply clear the entire context
                        slot.prompt_clear();
                    }
                }

                // stop, do not retry with smaller batch size
                throw std::runtime_error(err);
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            for (auto & slot : slots) {
                slot.adaptive_cycle_start_us = 0;
            }
            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size());
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        bool bootstrapped = false;
        if (spec) {
            for (auto & slot : slots) {
                if (!slot.bootstrap_pending || !slot.is_processing()) {
                    continue;
                }
                const uint64_t decode_id = llama_get_nextn_decode_id(ctx_tgt);
                // Bootstrap validates the exact decoded token suffix. Its legacy
                // descriptor must reference the rendered common_batch entries, with
                // explicit positions and complete sequence ownership.
                std::vector<llama_token> bootstrap_ids;
                std::vector<llama_pos> bootstrap_positions;
                std::vector<int32_t> bootstrap_counts;
                std::vector<std::vector<llama_seq_id>> bootstrap_owners;
                std::vector<llama_seq_id *> bootstrap_sequences;
                bool bootstrap_tokens_only = true;
                for (const auto & token : batch.view.tokens) {
                    bootstrap_tokens_only &= token.id != LLAMA_TOKEN_NULL && token.embd.data == nullptr;
                    bootstrap_ids.push_back(token.id);
                    bootstrap_positions.push_back(token.pos[0]);
                    bootstrap_owners.push_back({token.seq_id});
                    bootstrap_owners.back().insert(bootstrap_owners.back().end(),
                            token.seq_ids_extra.begin(), token.seq_ids_extra.end());
                    bootstrap_counts.push_back((int32_t) bootstrap_owners.back().size());
                }
                for (auto & owners : bootstrap_owners) {
                    bootstrap_sequences.push_back(owners.data());
                }
                llama_batch bootstrap_batch {};
                bootstrap_batch.n_tokens = batch.view.size();
                bootstrap_batch.token = bootstrap_ids.data();
                bootstrap_batch.pos = bootstrap_positions.data();
                bootstrap_batch.n_seq_id = bootstrap_counts.data();
                bootstrap_batch.seq_id = bootstrap_sequences.data();
                if (!bootstrap_tokens_only || !common_speculative_bootstrap(spec.get(), bootstrap_batch, decode_id)) {
                    const llama_pos pos_last = bootstrap_positions.empty() ? -1 : bootstrap_positions.back();
                    const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                    SLT_WRN(slot,
                            "target-only MTP bootstrap rejected (decode_id=%llu, decoded_suffix=%d, pos_last=%d, pos_max=%d, ubatch=%u); retrying with cold prefill\n",
                            (unsigned long long) decode_id, batch.view.size(), pos_last, pos_max,
                            llama_n_ubatch(ctx_tgt));
                    if (!slot.prompt_clear()) {
                        send_error(slot, "failed to clear slot memory", ERROR_TYPE_SERVER);
                        slot.release();
                        continue;
                    }
                    slot.bootstrap_cold_fallback = true;
                    slot.prompt_cache_reason = "mtp_bootstrap_cold_fallback";
                    slot.stats = {};
                    slot.state = SLOT_STATE_STARTED;
                    slot.i_batch = -1;
                    retry_cold = true;
                    return true;
                }
                slot.bootstrap_pending = false;
                slot.just_restored = false;
                bootstrapped = true;
                SLT_INF(slot, "target-only MTP bootstrap accepted: decoded_suffix=%d\n", batch.view.size());
                break;
            }
        }

        if (defer_off) {
            if (processed_spec) {
                if (deferred->dflash_deferred_rows++ == 0) {
                    deferred->dflash_deferred_first_pos = deferred_pos;
                }
                if (deferred->dflash_deferred_rows == server_slot::dflash_deferred_rows_max &&
                        !deferred->flush_dflash_features()) {
                    throw std::runtime_error("failed to flush full DFlash feature buffer");
                }
            } else if (!deferred->flush_dflash_features()) {
                throw std::runtime_error("failed to flush DFlash features before eager injection");
            }
        }
        inject_after_accept = !bootstrapped && can_defer && !deferred->spec_draft.empty() &&
            batch.view.size() == (int32_t) deferred->spec_draft.size() + 1 &&
            batch.view.size() <= (int32_t) std::min(llama_n_ubatch(ctx_tgt), llama_n_ubatch(ctx_dft));
        if (spec && !bootstrapped && !processed_spec && !inject_after_accept) {
            bool ok = true;
            const int64_t trace_process_start = dflash_trace_tick_us();
            const int64_t t_sync_start = ggml_time_us();
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });
            capture_guard.finish();
            dflash_trace("sync_process", trace_process_start, dflash_trace_tick_us(), batch.view.size());
            if (getenv("GGML_MTP_PROF")) {
                fprintf(stderr, "MTPPHASE phase=sync us=%lld n_tokens=%d\n",
                        (long long) (ggml_time_us() - t_sync_start), batch.view.size());
            }

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                for (auto & slot : slots) {
                    if (slot.is_processing()) {
                        slot.prompt_clear();
                    }
                }
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    if (!slot.copy_state_to(*child)) {
                        SLT_ERR(slot, "failed to copy prompt state to child %d; releasing child\n", child->id);
                        fail_slot(*child, "failed to copy prompt state to child");
                        continue;
                    }
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off, bool inject_after_accept) {
        bool migration_handoff_after_prompt = false;
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            const bool just_finished_prompt = slot.state == SLOT_STATE_DONE_PROMPT;
            if (just_finished_prompt) {
                slot.bootstrap_cold_fallback = false;
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                capture_slot_logits(slot, slot.i_batch - off);
                auto_save_prompt_checkpoint(slot);
                slot.state = SLOT_STATE_GENERATING;
                slot.adaptive_cycle_start_us = 0;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // F5: this is the start of one decode iteration (the non-speculative path
            // produces exactly one token per iteration). The base captured here makes
            // tokens_per_iteration exact instead of a running 1,2,3,...
            slot.stats.f5_begin_iteration();

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }
#if defined(LLAMA_F4_TEST_LOGIT_CAPTURE)
            if (!just_finished_prompt && !slot.can_speculate() &&
                    std::getenv("F4_TEST_LOGIT_CAPTURE")) {
                // This prefix has genuinely been decoded. Capture before the
                // next sampled token is appended, without changing cache data.
                capture_slot_logits(slot, tok_idx, false);
            }
#endif

            // capture this slot's last-token full-vocab logits for a possible disk
            // save. Cost: one ~n_vocab*4-byte copy per decoded token, incurred ONLY on
            // FULL/recurrent models AND only when slot saving is enabled (--slot-save-path set);
            // attention models and servers without slot-save pay nothing at all. The copy is
            // unavoidable for correctness: ctx logits are overwritten by the next slot's decode,
            // so a lazy read at SLOT_SAVE would be wrong under --parallel>1. Captured per-slot
            // from this slot's own tok_idx so it is correct for any N/interleave (never read
            // from the shared ctx at save time). common_sampler_sample already synchronized the
            // context above, so llama_get_logits_ith is valid here.
            if ((ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                 ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) && !params_base.slot_save_path.empty()) {
                const float * lg = llama_get_logits_ith(slot.ctx_tgt, tok_idx);
                if (lg) {
                    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                    slot.logits_last.assign(lg, lg + nv);
                    // Stamp the capture with the token count of the state it corresponds to.
                    // At this point process_token() has NOT yet appended the just-sampled token,
                    // so prompt.tokens.size() is exactly the length whose final token produced
                    // these logits - i.e. it matches the token_count a SLOT_SAVE would record.
                    slot.logits_last_n_tokens = (int32_t) slot.prompt.tokens.size();
                } else {
                    // capture failed -> invalidate so a later save never serializes stale logits
                    slot.logits_last.clear();
                    slot.logits_last_n_tokens = -1;
                }
            }

            slot.i_batch = -1;

            const auto accept_info = common_sampler_accept_with_info(slot.smpl.get(), id, true);
            (void) handle_loop_guard_accept(slot, accept_info);

            if (dflash_shadow_trace_enabled()) {
                dflash_shadow_trace({{"event", "token"}, {"request", slot.task->id}, {"slot", slot.id},
                    {"pos", slot.prompt.tokens.pos_next()}, {"token", id}, {"done_us", ggml_time_us()}});
            }

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            // An empty or discarded draft still costs time, but none of its proposals were verified.
            slot.adaptive_drafted_n = 0;
            slot.adaptive_proposed_n = 0;
            observe_adaptive_profit_cycle(slot, 0, 1, 0.0f, t_now);

            slot.stats.n_gen += 1;

            // F5 per-token decode timing (env-gated): inter-emission latency measured on
            // the token path, AFTER the context is synchronized (t_now) and BEFORE any text
            // is handed to the SSE layer -- so UTF-8 withholding and client buffering cannot
            // affect it. Two bounded vector pushes, nothing else.
            slot.stats.f5_record_token(t_now, false);
            slot.stats.f5_close_iteration(slot.stats.f5_token_ms.empty()
                    ? 0.0 : slot.stats.f5_token_ms.back());

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            const bool continue_generation = process_token(result, slot);
            if (slot.mtp_cycle_start_us != 0) {
                ++slot.mtp_cycle_passes;
                ++slot.mtp_cycle_nq;
            }
            slot.report_mtp_cycle(1, !continue_generation);
            if (!continue_generation) {
                // release slot because of stop condition
                if (!slot.flush_dflash_features()) {
                    throw std::runtime_error("failed to flush DFlash features at request finish");
                }
                slot.stats.update_gen_last();
                slot.print_timings();
                send_final_response(slot);
                auto_save_on_completion(slot);
                slot.release();

                return;
            }

            migration_handoff_after_prompt = migration_handoff_after_prompt ||
                    (just_finished_prompt && params_base.remote_attn_prefill == "migrate");

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);
            if (slot.mtp_cycle_start_us != 0) {
                ++slot.mtp_cycle_passes;
                slot.mtp_cycle_nq += uint32_t(slot.spec_i_batch.size());
                if (!slot.spec_is_replay) {
                    slot.mtp_cycle_proposed += uint32_t(n_draft);
                }
            }

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            const bool prof_mtp = getenv("GGML_MTP_PROF") != nullptr;
            const int64_t t_verify_start = ggml_time_us();
            int64_t sample_accept_us = 0;
            {
                // Worst-case rollback for this pass is n_draft (zero accepted).
                // server_speculative_rollback_requires_checkpoint() is monotonic in the
                // rollback size, so when even the worst case fits the seq_rm capability,
                // the checkpoint-restore branch below can never run and the sampler /
                // loop-guard snapshot would never be read. Decide BEFORE sampling mutates
                // the sampler; the FULL or out-of-window path keeps saving everything.
                const uint32_t target_rollback_limit = common_context_seq_rm_max_rollback(ctx_tgt);
                const bool may_restore_target = server_speculative_rollback_requires_checkpoint(
                        ctx_tgt_seq_rm_type, target_rollback_limit, n_draft);
                const bool capture_snapshot = may_restore_target || !spec_opt_lazy_snapshot();

                common_sampler_ptr smpl_save(capture_snapshot ? common_sampler_clone(slot.smpl.get()) : nullptr);

                // The loop guard observes sampler acceptance. A checkpoint restore discards
                // every speculative acceptance from this pass, so its token tail, telemetry,
                // and any force-close/stop action must be restored with the sampler.
                server_loop_guard loop_guard_save;
                int32_t loop_guard_interventions_save = slot.loop_guard_interventions;
                server_loop_guard_telemetry loop_guard_event_save;
                int32_t reasoning_output_tokens_save = 0;
                int32_t visible_output_tokens_save = 0;
                bool has_next_token_save = slot.has_next_token;
                stop_type stop_save {};
                std::string stop_detail_save;
                if (capture_snapshot) {
                    loop_guard_save = slot.loop_guard;
                    loop_guard_event_save = slot.loop_guard_event;
                    reasoning_output_tokens_save = slot.reasoning_output_tokens;
                    visible_output_tokens_save = slot.visible_output_tokens;
                    stop_save = slot.stop;
                    stop_detail_save = slot.stop_detail;
                }

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                const auto on_accept = make_loop_guard_accept_callback(slot);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());
                const bool can_rollback =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft <= llama_n_rs_seq(ctx_tgt));
                const int64_t trace_sample_start = dflash_trace_tick_us();
                const int64_t t_sample_wall_start = prof_mtp ? ggml_time_us() : 0;

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay, slot.spec_guard_token, on_accept);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            slot.spec_guard_token, on_accept);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q, false, on_accept);
                } else if (can_rollback && slot.task->params.sampling.temp > 0.0f &&
                           slot.spec_dists.size() == slot.spec_draft.size() && !on_accept) {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_dists);
                } else {
                    accepted = common_sampler_sample_and_accept_n(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, false, on_accept,
                            slot.uses_adaptive_dflash() && slot.adaptive_dm.dm_adaptive);
                }
                if (prof_mtp) {
                    sample_accept_us = ggml_time_us() - t_sample_wall_start;
                }
                dflash_trace("sample_accept", trace_sample_start, dflash_trace_tick_us(), (int) n_draft);
                slot.spec_i_batch.clear();

                GGML_ASSERT(accepted.size() >= 1);

                if (server_speculative_needs_replay(may_restore_target, n_draft, accepted.size())) {
                    const bool use_ckpt_dft = slot.draft_owns_state && server_speculative_rollback_requires_checkpoint(
                            ctx_dft_seq_rm_type, common_context_seq_rm_max_rollback(ctx_dft), n_draft);
                    if (trace > 0) {
                        SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                    }

                    // partial acceptance is not supported by the context -> truncate the draft and restore the state
                    const bool guard_fired = slot.loop_guard_interventions != loop_guard_interventions_save ||
                            (has_next_token_save && !slot.has_next_token);
                    slot.spec_guard_token = server_speculative_take_guard_token(accepted, guard_fired);
                    const uint32_t n_rollback = uint32_t(n_draft + 1 - accepted.size());
                    GGML_ASSERT(smpl_save != nullptr);
                    slot.spec_is_replay = true;
                    slot.adaptive_proposed_n = (int32_t) n_draft;
                    slot.spec_draft = std::move(accepted);
                    slot.spec_dists.clear();

                    const auto & ckpt = slot.spec_ckpt;

                    SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                    const int64_t t_rollback_start = prof_mtp ? ggml_time_us() : 0;
                    if (!restore_checkpoint_transaction(
                                slot, ckpt, slot.ctx_tgt, slot.draft_owns_state ? slot.ctx_dft : nullptr,
                                true, use_ckpt_dft, true)) {
                        SLT_ERR(slot, "%s", "failed to restore speculative checkpoint transaction\n");
                        fail_slot(slot, "failed to restore speculative checkpoint transaction");
                        return;
                    }

                    if (!slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1)) {
                        SLT_ERR(slot, "%s", "failed to trim speculative suffix after checkpoint restore; aborting request\n");
                        fail_slot(slot, "failed to trim speculative suffix after checkpoint restore");
                        return;
                    }

                    slot.prompt.tokens.keep_first(ckpt.n_tokens);
                    common_sampler_copy(smpl_save.get(), slot.smpl.get());
                    slot.loop_guard = loop_guard_save;
                    slot.loop_guard_interventions = loop_guard_interventions_save;
                    slot.loop_guard_event = loop_guard_event_save;
                    slot.reasoning_output_tokens = reasoning_output_tokens_save;
                    slot.visible_output_tokens = visible_output_tokens_save;
                    slot.has_next_token = has_next_token_save;
                    slot.stop = stop_save;
                    slot.stop_detail = stop_detail_save;

                    if (prof_mtp) {
                        // This pass replays: verify_ms here is the full sample+rollback
                        // span; report the split so the rollback cost is not hidden.
                        const int64_t rollback_us = ggml_time_us() - t_rollback_start;
                        const int64_t verify_us = ggml_time_us() - t_verify_start;
                        fprintf(stderr, "MTPPHASE phase=verify_rollback us=%lld sample_accept_us=%lld "
                                "rollback_us=%lld n_draft=%zu n_rollback=%u\n",
                                (long long) verify_us, (long long) sample_accept_us,
                                (long long) rollback_us, n_draft, n_rollback);
                    }
                    return;
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                const int64_t trace_remote_trim_start = dflash_trace_tick_us();
                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);
                common_speculative_shadow_commit(spec.get(), slot.id, accepted);
                if (dflash_shadow_trace_enabled()) {
                    const auto & dp = common_speculative_get_draft_params(spec.get(), slot.id);
                    // Only final acceptance is authoritative; a pass that rolls
                    // back above must not publish its provisional tokens.
                    dflash_shadow_trace({{"event", "commit"}, {"request", slot.task->id}, {"slot", slot.id},
                        {"pos0", dp.pos0}, {"anchor", dp.id_last}, {"confirmed", accepted},
                        {"draft_n", n_draft}, {"replay", slot.spec_is_replay}, {"done_us", ggml_time_us()}});
                }
                dflash_trace("remote_trim", trace_remote_trim_start, dflash_trace_tick_us(), (int) n_draft);

                slot.spec_draft = std::move(accepted);
                slot.spec_dists.clear();
            }

            const auto ids = std::move(slot.spec_draft);
            if (inject_after_accept) {
                if (!common_speculative_dflash_inject_rows(
                        spec.get(), slot.id, 0, batch.view.tokens.front().pos[0], (int32_t) ids.size())) {
                    slot.prompt_clear();
                    throw std::runtime_error("failed to inject accepted DFlash target features");
                }
                SLT_DBG(slot, "DFlash injected %zu of %zu verified target rows\n", ids.size(), n_draft + 1);
            }
            const int64_t t_now = ggml_time_us();
            // NOTE: verify_ms spans ONLY sampling/acceptance/trim. It deliberately
            // excludes the target forward (reported as MTPTGT us=) and the MTP
            // catch-up common_speculative_process (reported as MTPPHASE phase=sync),
            // both of which happen before t_verify_start. The full per-token cycle
            // needs complete wall accounting; MTPCYCLE also includes checkpoint,
            // replay, emission and queue time rather than summing phase samples.
            const float verify_ms = (float) (t_now - t_verify_start) / 1000.0f;
            if (prof_mtp) {
                fprintf(stderr, "MTPPHASE phase=verify us=%lld sample_accept_us=%lld n_draft=%zu\n",
                        (long long) (t_now - t_verify_start), (long long) sample_accept_us, n_draft);
            }

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && slot.spec_guard_token == LLAMA_TOKEN_NULL && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;
            slot.mtp_cycle_accepted += uint32_t(n_accepted);
            slot.spec_guard_token = LLAMA_TOKEN_NULL;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            slot.adaptive_drafted_n = slot.adaptive_proposed_n > 0 ? slot.adaptive_proposed_n : (int) n_draft;
            slot.adaptive_proposed_n = 0;
            observe_adaptive_profit_cycle(slot, (int) n_accepted, (int) ids.size(), verify_ms, t_now);

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            const int64_t trace_commit_start = dflash_trace_tick_us();
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            dflash_trace("commit_prompt", trace_commit_start, dflash_trace_tick_us(), (int) n_accepted);
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            const int64_t trace_kv_start = dflash_trace_tick_us();
            if (!slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1)) {
                SLT_ERR(slot, "%s", "failed to remove rejected draft suffix; aborting request\n");
                fail_slot(slot, "failed to remove rejected draft suffix");
                return;
            }
            dflash_trace("kv_remove", trace_kv_start, dflash_trace_tick_us(), (int) n_draft);

            const int64_t trace_emit_start = dflash_trace_tick_us();
            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                // F5: token accepted inside a speculative step. Marked so the consumer
                // rejects per-token p95 unless every iteration yielded exactly 1 token.
                slot.stats.f5_record_token(ggml_time_us(), true);

                const bool is_last = (i + 1 == ids.size());
                if (!process_token(result, slot, is_last)) {
                    slot.report_mtp_cycle(i + 1, true);
                    slot.print_timings();
                    send_final_response(slot);
                    auto_save_on_completion(slot);
                    slot.release();

                    return;
                }
            }
            dflash_trace("emit_tokens", trace_emit_start, dflash_trace_tick_us(), (int) ids.size());
            slot.report_mtp_cycle(ids.size(), false);

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });

        if (migration_handoff_after_prompt) {
            const int32_t handoff_status = llama_context_prefill_migration_handoff(ctx_tgt, true);
            SRV_INF("prefill-migrate decode handoff result=%d\n", handoff_status);
            if (handoff_status == LLAMA_PREFILL_MIGRATION_SCHEDULER_FAILED ||
                    handoff_status == LLAMA_PREFILL_MIGRATION_ERROR) {
                throw std::runtime_error("KVarN handoff could not reserve a usable graph scheduler");
            }
            if (handoff_status == LLAMA_PREFILL_MIGRATION_STATIC_REMOTE) {
                SRV_INF("%s", "decode uses static remote placement for this profile\n");
            } else if (handoff_status == LLAMA_PREFILL_MIGRATION_OWNER_UNCHANGED) {
                SRV_WRN("%s", "could not move completed prompt KVarN cache to Vulkan; decode will use its current owner\n");
            }
        }
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int active_n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    int n_ctx_slot() const {
        if (common_context_is_adaptive(params_base) && adaptive_long_ctx > 0) {
            return adaptive_max_ctx();
        }
        return active_n_ctx_slot();
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // The caller synchronizes every successful decode before reaching here.
    void metrics_post_decode(int32_t off, int32_t n_tokens) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        // Publish completed prompt-only batches too, without another synchronization.
        metrics_flush_prompt();

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
    impl->gpu_power.shutdown();
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

server_context_adaptive_status server_context::get_adaptive_status() const {
    return impl->get_adaptive_status();
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (data.contains("prompt_parts") && data.at("prompt_parts").is_array() && !data.at("prompt_parts").empty()) {
            // OAI-compat chat path with input-marking metadata from the jinja
            // template: use the shared input-marking-aware tokenization, which
            // also handles media interleaving. This must run before the MTMD
            // branch so that chat requests served by multimodal-capable models
            // (mctx != nullptr) receive the special-token protection too,
            // even when no media is attached.
            std::vector<common_chat_prompt_part> parts;
            for (const auto & p : data.at("prompt_parts")) {
                parts.push_back({p.at("text").get<std::string>(), p.at("is_input").get<bool>()});
            }
            inputs.push_back(server_tokenize_prompt_parts(ctx_server.vocab, ctx_server.mctx, parts, files, ctx_server.init_opt, /*add_special=*/true));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD (no prompt_parts, e.g. legacy templates).
            // TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json.is_null()) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    // A progress-only partial and the explicit begin marker can
                    // intentionally have no wire payload.  Do not serialize
                    // that internal sentinel as an OpenAI `data: null` event;
                    // keep the stream open so the next real result is sent.
                    if (res_json.is_null()) {
                        output.clear();
                        return true;
                    } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json adaptive_status_to_json(const server_context_adaptive_status & status) {
    return json {
        {"enabled",              status.enabled},
        {"profile",              status.profile},
        {"state",                status.state},
        {"context_size",         status.context_size},
        {"context_size_long",    status.context_size_long},
        {"mtp_weights_resident", status.mtp_weights_resident},
    };
}

static json get_res_model_info(const server_context_meta & meta, const server_context_adaptive_status & status) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    json result = {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
    if (status.enabled) {
        result["adaptive_context"] = adaptive_status_to_json(status);
    }
    return result;
}

static json get_res_models(const server_context_meta & meta, const common_params & params,
                           const server_context_adaptive_status & status) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    json result = json{
        {"models", json::array({
            format_codex_model_entry(meta.model_name, params.n_ctx, meta.has_mtmd),
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta, status),
        })},
    };
    if (status.enabled) {
        result["adaptive_context"] = adaptive_status_to_json(status);
    }
    return result;
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping,
                          const server_context_adaptive_status & status) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    tparams.reasoning_loop_guard = params.reasoning_loop_guard;
    tparams.sampling.reasoning_budget_tracking = true;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
        { "ui_agent",                    params.ui_agent },
    };
    if (status.enabled) {
        props["adaptive_context"] = adaptive_status_to_json(status);
    }


    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta, ctx_server.get_adaptive_status());
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        const std::string action = req.get_param("action");
        json request_data = json::object();
        if (action == "save" || action == "restore" || (action == "erase" && !req.body.empty())) {
            request_data = json::parse(req.body);
        }
        const bool route_target_no_mtp = request_data.value("route_target_no_mtp", false);
        const bool route_state_transfer = request_data.value("route_state_transfer", false);
        const bool route_available = route_state_transfer && !router_state_dir_from_env().empty();
        if ((route_state_transfer || route_target_no_mtp) && !route_available) {
            res->error(format_error_response("Router state directory is unavailable", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        if (params.slot_save_path.empty() && !route_available) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
res->ok(get_res_props(*meta, params, false, ctx_server.get_adaptive_status()));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta, params, ctx_server.get_adaptive_status()));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const size_t set_size = decision.set_size(questions);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || set_size > 0;
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (set_size > 0) {
                for (size_t i = 0; i < questions.size(); i += set_size) {
                    const std::vector<server_decision_question> set(questions.begin() + i, questions.begin() + std::min(questions.size(), i + set_size));
                    server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                    task.id = rd.get_new_id();
                    decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                    tasks.push_back(std::move(task));
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += question.options.size();
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    const bool route_state_transfer = request_data.value("route_state_transfer", false);
    const std::string slot_path = route_state_transfer ? router_state_dir_from_env() : params.slot_save_path;
    if (slot_path.empty()) {
        res->error(format_error_response("Router state directory is unavailable", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }
    std::string filepath = slot_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        task.slot_action.route_state_transfer = route_state_transfer;
        task.slot_action.route_target_no_mtp = request_data.value("route_target_no_mtp", false);
        task.slot_action.route_state_reuse = request_data.value("route_state_reuse", false);
        task.slot_action.native_stream = request_data.value("native_stream", false);
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    const bool route_state_transfer = request_data.value("route_state_transfer", false);
    const std::string slot_path = route_state_transfer ? router_state_dir_from_env() : params.slot_save_path;
    if (slot_path.empty()) {
        res->error(format_error_response("Router state directory is unavailable", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }
    std::string filepath = slot_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        task.slot_action.route_state_transfer = route_state_transfer;
        task.slot_action.route_target_no_mtp = request_data.value("route_target_no_mtp", false);
        task.slot_action.route_state_reuse = request_data.value("route_state_reuse", false);
        task.slot_action.native_stream = request_data.value("native_stream", false);
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session; // dummy, unused
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (body_parsed.contains("prompt_parts") && body_parsed.at("prompt_parts").is_array() && !body_parsed.at("prompt_parts").empty()) {
        std::vector<common_chat_prompt_part> parts;
        for (const auto & p : body_parsed.at("prompt_parts")) {
            parts.push_back({p.at("text").get<std::string>(), p.at("is_input").get<bool>()});
        }
        n_tokens = server_tokenize_prompt_parts(ctx_server.vocab, ctx_server.mctx, parts, files, ctx_server.init_opt, /*add_special=*/true, /*is_placeholder=*/true).size();
    } else if (ctx_server.mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt, true).size();
    } else {
        n_tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        const auto status = ctx_server.get_adaptive_status();
        cached_models  = get_res_models(*meta, params, status);
        cached_props   = get_res_props(*meta, params, true, status);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
