#include "llama-cpp.h"

#include <cmath>
#include <initializer_list>

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    llama_backend_init();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    auto mparams = llama_model_default_params();
    mparams.devices = cpu_only;
    mparams.n_gpu_layers = 0;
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
}
