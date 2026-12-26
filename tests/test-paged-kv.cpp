#include "llama-cpp.h"

#include <cmath>
#include <initializer_list>
#include <vector>

static void test_kvarn(llama_model * model, llama_context_params params) {
    params.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V4_G128);
    GGML_ASSERT(!llama_init_from_model(model, params)); // 16-token pages
    params.block_size = 128;
    params.n_ctx = 1024;
    params.n_batch = params.n_ubatch = 64;
    params.n_seq_max = 2;
    params.n_rs_seq = 4;
    params.kv_paged_dynamic = true;
    params.n_gpu_blocks_initial = params.n_gpu_blocks_growth = 2;

    bool stored_records = false;
    params.cb_eval_user_data = &stored_records;
    params.cb_eval = [](ggml_tensor * tensor, bool ask, void * data) {
        if (ask && tensor->op == GGML_OP_KVARN_STORE) {
            *static_cast<bool *>(data) = true;
        }
        return false;
    };
    const llama_context_ptr shared{llama_init_from_model(model, params)};
    const llama_context_ptr solo{llama_init_from_model(model, params)};
    GGML_ASSERT(shared && solo);

    auto decode = [](llama_context * ctx, int32_t pos, int32_t count, int32_t sequences) {
        auto batch = llama_batch_init(count * sequences, 0, 1);
        for (int32_t s = 0; s < sequences; ++s) {
            for (int32_t i = 0; i < count; ++i) {
                const int32_t index = batch.n_tokens++;
                batch.token[index] = 1 + (pos + i + 13 * s) % 31;
                batch.pos[index] = pos + i;
                batch.n_seq_id[index] = 1;
                batch.seq_id[index][0] = s;
                batch.logits[index] = i == count - 1;
            }
        }
        const int32_t result = llama_decode(ctx, batch);
        llama_batch_free(batch);
        GGML_ASSERT(result == 0);
    };

    // Both sequences cross a page boundary. Their interleaved allocations
    // force the pool to grow while committed records and FP16 rows are live.
    for (int32_t pos = 0; pos < 384; pos += 32) {
        decode(shared.get(), pos, 32, 2);
        decode(solo.get(), pos, 32, 1);
    }
    GGML_ASSERT(stored_records);
    const int32_t vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto compare = [&]() {
        const float * a = llama_get_logits_ith(shared.get(), 0);
        const float * b = llama_get_logits_ith(solo.get(), 0);
        GGML_ASSERT(a && b);
        for (int32_t i = 0; i < vocab_size; ++i) {
            GGML_ASSERT(std::isfinite(a[i]) && std::abs(a[i] - b[i]) < 0.001f);
        }
    };
    // Keep an independent reference before the one-token batches overwrite
    // the live state. Comparing only the two restored contexts could miss a
    // matching stale recurrent row in both.
    const float * logits = llama_get_logits_ith(solo.get(), -1);
    GGML_ASSERT(logits);
    const std::vector<float> at_383(logits, logits + vocab_size);
    for (int32_t pos : { 384, 385, 386 }) {
        decode(shared.get(), pos, 1, 2);
        decode(solo.get(), pos, 1, 1);
        compare();
    }
    // Reopen a sealed page from staging, then recycle the other slot.
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(shared.get()), 0, 383, -1));
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(solo.get()), 0, 383, -1));
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(shared.get()), 1, -1, -1));
    decode(shared.get(), 383, 1, 1);
    decode(solo.get(), 383, 1, 1);
    compare();
    logits = llama_get_logits_ith(solo.get(), -1);
    for (int32_t i = 0; i < vocab_size; ++i) {
        GGML_ASSERT(std::abs(at_383[i] - logits[i]) < 0.001f);
    }
    GGML_ASSERT(llama_perf_context(shared.get()).n_reused > 0);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2 || argc == 3);
    llama_backend_init();
    auto * device = argc == 3 ? ggml_backend_dev_by_name(argv[2]) : nullptr;
    if (argc == 3 && !device) {
        return 77; // requested backend unavailable
    }
    ggml_backend_dev_t devices[] = { device, nullptr };
    auto mparams = llama_model_default_params();
    mparams.devices = devices;
    mparams.n_gpu_layers = device ? 999 : 0;
    const llama_model_ptr model{llama_model_load_from_file(argv[1], mparams)};
    GGML_ASSERT(model);

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = cparams.n_ubatch = 16;
    cparams.n_threads = cparams.n_threads_batch = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.kv_paged = true;
    cparams.kv_unified = false;
    cparams.block_size = 16;
    cparams.n_gpu_blocks = 8;
    cparams.n_cpu_blocks = 1;
    const llama_context_ptr ctx{llama_init_from_model(model.get(), cparams)};
    GGML_ASSERT(ctx);

    llama_token prompt[] = { 1, 2, 3, 4 };
    GGML_ASSERT(llama_decode(ctx.get(), llama_batch_get_one(prompt, 4)) == 0);
    for (llama_token token : { 5, 6, 7 }) {
        GGML_ASSERT(llama_decode(ctx.get(), llama_batch_get_one(&token, 1)) == 0);
        const auto * logits = llama_get_logits_ith(ctx.get(), -1);
        GGML_ASSERT(logits && std::isfinite(logits[0]));
    }
    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 6);
    GGML_ASSERT(llama_perf_context(ctx.get()).n_reused > 0);
    test_kvarn(model.get(), cparams);
}
