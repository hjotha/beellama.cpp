#include "models.h"
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid.h"
#include "llama-ext.h"
#include "ggml-remote-attn.h"
#include "llama-kv-cache-kvarn.h"
#include "llama-wavefront.h"
#include <deque>

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const bool mtp_only = (hparams.n_layer_nextn > 0) && (ml.get_weight("blk.0.attn_norm.weight") == nullptr);
    if (params.split_mtp_weights) {
        if (mtp_only || !ml.load_mtp || hparams.n_layer() == 0 || hparams.n_layer_nextn != 1) {
            throw std::runtime_error("separate MTP weights require a complete target with one embedded MTP head");
        }
        // load_hparams bounds all layers by LLAMA_MAX_LAYERS and nextn by all layers.
        ml.mtp_layer_begin = static_cast<int32_t>(hparams.n_layer());
    }
    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // optional projection of the embeddings output
    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_embd_out() }, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   { hparams.n_embd_out() },         TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            const int separate_flags = flags & TENSOR_SKIP ? flags | TENSOR_NOT_REQUIRED : flags;
            layer.wqkv_z = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il), { n_embd, key_dim * 2 + value_dim * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_z) {
                layer.wqkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,  "weight", il), { n_embd, key_dim * 2 + value_dim }, separate_flags);
                layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, value_dim }, separate_flags);
            }
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il), { n_embd, n_v_heads * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.ssm_beta_alpha_cat) {
                layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", il), { n_embd, n_v_heads }, separate_flags);
                layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", il), { n_embd, n_v_heads }, separate_flags);
            }
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        if (!layer_tensor_sources.empty() && layer_tensor_sources[i] != (uint32_t) i) {
            layers[i] = layers[layer_tensor_sources[i]];
        } else {
            load_block_trunk(i, trunk_flags);
        }
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen35::graph::graph(const llama_model & model, const llm_graph_params & params, helper_only_tag) :
    graph_base(model, params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // one pass over the devices for the per-layer path choices; ggml_backend_dev_type used to be a
    // full cudaGetDeviceProperties per call, and this ran twice per recurrent layer
    for (const auto & ldev : model.devices) {
        if (ldev.dev == nullptr) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ldev.dev);
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (reg_name == nullptr) {
            gdn_state_rows_dev_ok = false;
            gdn_raw_gates_dev_ok  = false;
            break;
        }
        // integrated GPUs (e.g. unified-memory CUDA devices) report IGPU, not GPU
        const bool is_gpu = ggml_backend_dev_type(ldev.dev) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                            ggml_backend_dev_type(ldev.dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
        if (is_gpu && strcmp(reg_name, "MTL") != 0) {
            // The rows-indexed state read (src[6]) is now implemented in the CUDA
            // gated_delta_net kernel. Enable it on CUDA opt-in (GGML_GDN_CUDA_ROWS)
            // so the gathered path stays the default and the two can be A/B compared
            // for correctness and speed on the same binary. Other GPU backends still
            // lack the kernel and must keep the gathered form.
            static const bool cuda_rows_optin = getenv("GGML_GDN_CUDA_ROWS") != nullptr;
            if (!(cuda_rows_optin && strcmp(reg_name, "CUDA") == 0)) {
                gdn_state_rows_dev_ok = false;
            }
        }
        if (strcmp(reg_name, "MTL") != 0 && strcmp(reg_name, "CUDA") != 0 &&
            strcmp(reg_name, "ROCm") != 0 && strcmp(reg_name, "MUSA") != 0 && strcmp(reg_name, "CPU") != 0) {
            gdn_raw_gates_dev_ok = false;
        }
    }

}

llama_model_qwen35::graph::graph(const llama_model & model, const llm_graph_params & params) :
    graph(model, params, helper_only_tag{}) {
    if (params.wavefront_tile_size != 0) {
        build_wavefront(params);
        return;
    }

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // multi-layer hidden-state tap: collect the captured layer outputs here in
    // capture order, then concatenate them along dim0 after the layer loop.
    std::vector<ggml_tensor *> h_capture(cparams.n_capture_layers, nullptr);

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
        }

        if (il == n_layer - 1 && inp_out_ids && cparams.embeddings_nextn_masked && cparams.n_capture_layers == 0) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // Dense FFN layer - without residual connection
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;

        // multi-layer hidden-state tap: if this layer index is registered for
        // capture, slice it to the requested output rows (masked layout) and
        // stash it in the matching capture slot. Slot order == capture order, so
        // the post-loop concat width is [n_capture * n_embd] in the order the
        // caller requested, independent of the order layers are visited.
        for (uint32_t c = 0; c < cparams.n_capture_layers; ++c) {
            if (cparams.capture_layer_idx[c] == il) {
                ggml_tensor * cap = cur;
                if (cparams.embeddings_nextn_masked && inp_out_ids) {
                    cap = ggml_get_rows(ctx0, cap, inp_out_ids);
                }
                cb(cap, "h_capture", il);
                h_capture[c] = cap;
            }
        }
    }
    cur = inpL;
    // multi-layer hidden-state tap: concatenate captured layers along dim0 into a
    // single [n_capture * n_embd, n_outputs] tensor for one bulk host copy.
    if (cparams.n_capture_layers > 0) {
        ggml_tensor * cap = h_capture[0];
        GGML_ASSERT(cap && "capture layer 0 was not produced (index out of executed range?)");
        for (uint32_t c = 1; c < cparams.n_capture_layers; ++c) {
            GGML_ASSERT(h_capture[c] && "a requested capture layer was not produced");
            cap = ggml_concat(ctx0, cap, h_capture[c], 0);
        }
        cb(cap, "h_capture_cat", -1);
        res->t_h_capture = cap;

        // The capture concat chain is a side-branch off the per-layer outputs,
        // not reachable by traversing backward from the logits tensor expanded
        // below -- without this it's built but never added to gf, so the
        // scheduler never visits or backend-assigns it (ggml_set_output() alone
        // marks intent, it doesn't add the node to the graph).
        ggml_build_forward_expand(gf, cap);
    }

    build_output(cur, inp_out_ids);
}

void llama_model_qwen35::graph_base::build_output(ggml_tensor * cur, ggml_tensor * inp_out_ids) {
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    // Keep KV/recurrent updates (and unmasked nextn hidden states) in the graph
    // on output-free ubatches without running the full-ubatch LM head.
    if (n_outputs == 0 && !cparams.embeddings) {
        ggml_build_forward_expand(gf, cur);
        return;
    }

    if ((!cparams.embeddings_nextn_masked || cparams.n_capture_layers > 0) && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_finish(
        ggml_tensor * cur, ggml_tensor * residual, int il) {
    cur = ggml_add(ctx0, cur, residual);
    cb(cur, "attn_residual", il);
    auto * ffn_residual = cur;
    cur = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "attn_post_norm", il);
    cur = build_layer_ffn(cur, il);
    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "post_ffn", il);
    cur = build_cvec(cur, il);
    cb(cur, "l_out", il);
    return cur;
}

void llama_model_qwen35::graph::build_wavefront(const llm_graph_params & params) {
    GGML_ASSERT(params.wavefront_tile_size == 64 || params.wavefront_tile_size == 128 || params.wavefront_tile_size == 256 || params.wavefront_tile_size == 512);
    GGML_ASSERT(cparams.n_rs_seq == 0 && cparams.n_capture_layers == 0 && ubatch.n_seqs == 1);
    llama_wavefront::wavefront_plan plan;
    std::string error;
    if (!llama_wavefront::partition_ubatch_causal_tiles(ubatch, params.wavefront_tile_size,
            uint32_t(n_layer), cparams.kv_position_split_p, 0, plan, error)) {
        throw std::runtime_error("wavefront graph: " + error);
    }
    if (params.wavefront_tile_size == 256 && !llama_wavefront::is_serving_n256_plan(plan)) {
        throw std::runtime_error("wavefront NxN256 requires exactly two or four complete overflow tiles");
    }
    if (params.wavefront_tile_size == 512 && !llama_wavefront::is_serving_n512_plan(plan)) {
        throw std::runtime_error("wavefront Nx512 requires 2 to 8 complete overflow tiles");
    }
    auto * embeddings = build_inp_embd(model.tok_embd);
    cb(embeddings, "model.input_embed", -1);
    auto * input = build_inp_mem_hybrid();
    auto * positions = build_inp_pos();
    auto * out_ids = build_inp_out_ids();
    auto * attn = input->get_attn();
    GGML_ASSERT(attn && attn->self_overflow_cell_idxs);

    std::vector<int> group_end;
    for (int il = 0; il < n_layer; ++il) {
        if (!hparams.is_recr(il)) group_end.push_back(il);
    }
    GGML_ASSERT(!group_end.empty() && group_end.back() == n_layer - 1);
    const uint32_t groups = uint32_t(group_end.size());
    const uint32_t tiles = plan.n_tiles;
    const char * split_option = std::getenv("GGML_RKVA_WAVEFRONT_LOCAL_SPLIT");
    const bool split_local_512 = params.wavefront_tile_size == 512 && split_option &&
            std::strcmp(split_option, "1") == 0;
    std::vector<llm_graph_params> tile_params(tiles, params);
    std::vector<std::unique_ptr<graph>> helpers;
    // A 512-query RPC may contain two independent N256 local computations.
    // Keep these params alive as long as their helper graph objects.
    std::vector<llm_graph_params> half_params(tiles * 2, params);
    std::vector<std::unique_ptr<graph>> half_helpers(tiles * 2);
    std::vector<std::unique_ptr<llm_graph_input_attn_kv>> tile_inputs;
    std::vector<std::unique_ptr<llm_graph_input_attn_kv>> half_inputs(tiles * 2);
    std::vector<ggml_tensor *> tile_pos(tiles);
    std::vector<ggml_tensor *> half_pos(tiles * 2, nullptr);
    std::vector<std::vector<ggml_tensor *>> activations(groups + 1,
            std::vector<ggml_tensor *>(tiles, nullptr));
    helpers.reserve(tiles);
    tile_inputs.reserve(tiles);
    for (uint32_t t = 0; t < tiles; ++t) {
        const auto & tile = plan.tiles[t];
        tile_params[t].ubatch = plan.ubatch_tiles[t];
        tile_params[t].wavefront_tile_size = 0; // helpers never recursively build a parent graph
        helpers.emplace_back(new graph(model, tile_params[t], helper_only_tag{}));
        if (params.wavefront_tile_size == 512) {
            for (uint32_t half = 0; half < 2; ++half) {
                std::vector<int32_t> selection(256);
                for (uint32_t i = 0; i < 256; ++i) selection[i] = int32_t(half * 256 + i);
                auto & hp = half_params[t * 2 + half];
                hp.ubatch = llama_ubatch_subset(plan.ubatch_tiles[t], selection);
                hp.wavefront_tile_size = 0;
                half_helpers[t * 2 + half].reset(new graph(model, hp, helper_only_tag{}));
                if (split_local_512) {
                    half_inputs[t * 2 + half] = build_wavefront_attn_input(attn, tile.token_offset + half * 256, 256, true);
                }
            }
        }
        tile_inputs.push_back(build_wavefront_attn_input(attn, tile.token_offset, tile.n_tokens));
        activations[0][t] = ggml_view_2d(ctx0, embeddings, embeddings->ne[0], tile.n_tokens,
                embeddings->nb[1], size_t(tile.token_offset)*embeddings->nb[1]);
        // M-RoPE positions are component-major. A flat offset would silently
        // splice component 0 of one tile with component 1 of another tile.
        GGML_ASSERT(positions->ne[0] % ubatch.n_tokens == 0);
        const int64_t components = positions->ne[0] / ubatch.n_tokens;
        tile_pos[t] = ggml_reshape_1d(ctx0, ggml_cont(ctx0,
                ggml_view_2d(ctx0, positions, tile.n_tokens, components,
                    size_t(ubatch.n_tokens)*positions->nb[0], size_t(tile.token_offset)*positions->nb[0])),
                int64_t(tile.n_tokens)*components);
        if (params.wavefront_tile_size == 512) {
            auto * matrix = ggml_reshape_2d(ctx0, tile_pos[t], 512, components);
            for (uint32_t half = 0; half < 2; ++half) {
                auto * view = ggml_view_2d(ctx0, matrix, 256, components, matrix->nb[1],
                        size_t(half * 256) * matrix->nb[0]);
                half_pos[t * 2 + half] = ggml_reshape_1d(ctx0, ggml_cont(ctx0, view), 256 * components);
            }
        }
    }
    // llm_graph_context constructors bind res->params. Restore the one parent
    // identity before allocation/reuse; the helpers never own an input setter.
    res->set_params(params);
    if (params.wavefront_tile_size == 128 && ubatch.n_tokens == 256 && tiles == 2 &&
            !cparams.embeddings && !cparams.embeddings_nextn && !cparams.embeddings_nextn_masked) {
        // Keep all local Qwen operations at the serial N256 width. Only the
        // remote/local split attention is divided into two 128-query RPCs.
        // Two ordered submissions overlap while retaining same-layer history.
        auto * current = embeddings;
        int sections[4];
        std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);
        const float scale = hparams.f_attention_scale == 0.0f ?
                1.0f / sqrtf(float(hparams.n_embd_head_v())) : hparams.f_attention_scale;
        uint32_t submissions = 0;
        for (int il = 0; il < n_layer; ++il) {
            auto * residual = current;
            current = build_norm(current, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            if (hparams.is_recr(il)) {
                current = build_layer_attn_linear(input->get_recr(), current, il);
            } else {
                auto terms = build_layer_attn_terms(current, positions, sections, il);
                position_split_rpc_packet packets[2];
                for (uint32_t t = 0; t < 2; ++t) {
                    auto slice = [&](ggml_tensor * value) {
                        auto * view = ggml_view_3d(ctx0, value, value->ne[0], value->ne[1], 128,
                                value->nb[1], value->nb[2], size_t(t * 128) * value->nb[2]);
                        return ggml_cont(ctx0, view);
                    };
                    packets[t] = helpers[t]->build_attn_position_split_rpc_prepare(tile_inputs[t].get(),
                            slice(terms.q), slice(terms.k), slice(terms.v), scale, il, tile_pos[t], true);
                    ggml_remote_attn_range_set_wavefront(packets[t].range);
                    ++submissions;
                }
                // Both remote ranges are already submitted. Build the N256
                // local attention once, then merge only after both waits.
                auto local = build_attn_position_split_rpc_prepare(attn, terms.q, terms.k, terms.v,
                        scale, il, positions, false, &packets[0]);
                current = build_attn_position_split_rpc_complete(local, &packets[1]);
                current = build_layer_attn_finish(current, terms.gate, il);
            }
            current = build_layer_finish(current, residual, il);
            ggml_build_forward_expand(gf, current);
        }
        current = build_norm(current, model.output_norm, nullptr, LLM_NORM_RMS, -1);
        cb(current, "h_nextn", -1);
        res->t_h_nextn = current;
        // Same as build_output(): out_ids is null for output-free ubatches, so
        // a get_rows-less LM head would project every parent row (~485 MiB f32
        // logits for N512 on a 248k vocab) and OOM the overflow prefill.
        if (n_outputs == 0 && !cparams.embeddings) {
            ggml_build_forward_expand(gf, current);
            return;
        }
        if (out_ids && !cparams.embeddings_nextn_masked) current = ggml_get_rows(ctx0, current, out_ids);
        cb(current, "result_norm", -1);
        res->t_embd = current;
        current = build_lora_mm(model.output, current, model.output_s);
        cb(current, "result_output", -1);
        res->t_logits = current;
        ggml_build_forward_expand(gf, current);
        LLAMA_LOG_INFO("RKVA wavefront graph: tile=128 tiles=2 groups=%u logical_rpc=%u envelopes=%u max_outstanding=2 parent_tokens=256 final_ffn_rows=256 masked=0\n",
                groups, submissions, submissions);
        return;
    }
    std::vector<recurrent_tile_chain> states(static_cast<size_t>(n_layer));
    struct pending_cell {
        position_split_rpc_packet packet;
        position_split_rpc_packet local_halves[2];
        attention_terms terms = {};
        ggml_tensor * residual = nullptr;
    };
    std::vector<pending_cell> cells(size_t(groups)*tiles);
    std::vector<ggml_tensor *> terminal_attn(tiles, nullptr);
    std::vector<ggml_tensor *> terminal_residual(tiles, nullptr);
    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);
    const float scale = hparams.f_attention_scale == 0.0f ?
            1.0f / sqrtf(float(hparams.n_embd_head_v())) : hparams.f_attention_scale;
    uint32_t outstanding = 0, peak = 0, submissions = 0, envelopes = 0;
    const uint32_t rpc_batch = cparams.rkva_wavefront_rpc_batch;
    const auto execution = llama_wavefront::build_serving_schedule(groups, tiles, rpc_batch);
    for (size_t si = 0; si < execution.size(); ++si) {
        const auto & step = execution[si];
        auto & helper = *helpers[step.tile];
        auto & cell = cells[size_t(step.group)*tiles + step.tile];
        const int end = group_end[step.group];
        if (step.action == llama_wavefront::serving_step::phase::PREPARE) {
            auto * cur = activations[step.group][step.tile];
            GGML_ASSERT(cur && outstanding < (rpc_batch == 4 ? 4u : 2u));
            const int first = step.group == 0 ? 0 : group_end[step.group - 1] + 1;
            for (int il = first; il < end; ++il) {
                GGML_ASSERT(hparams.is_recr(il));
                if (params.wavefront_tile_size == 512) {
                    ggml_tensor * combined = nullptr;
                    for (uint32_t half = 0; half < 2; ++half) {
                        auto & local = *half_helpers[step.tile * 2 + half];
                        auto * residual = ggml_view_2d(ctx0, cur, cur->ne[0], 256, cur->nb[1],
                                size_t(half * 256) * cur->nb[1]);
                        auto * part = local.build_norm(residual, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
                        local.tile_chain = &states[size_t(il)];
                        part = local.build_layer_attn_linear(input->get_recr(), part, il);
                        local.tile_chain = nullptr;
                        part = local.build_layer_finish(part, residual, il);
                        ggml_build_forward_expand(gf, part);
                        combined = combined ? ggml_concat(ctx0, combined, part, 1) : part;
                    }
                    cur = combined;
                } else {
                    auto * residual = cur;
                    cur = helper.build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
                    helper.tile_chain = &states[size_t(il)];
                    cur = helper.build_layer_attn_linear(input->get_recr(), cur, il);
                    cur = helper.build_layer_finish(cur, residual, il);
                    ggml_build_forward_expand(gf, cur);
                }
            }
            helper.tile_chain = nullptr;
            cell.residual = cur;
            if (params.wavefront_tile_size == 512) {
                attention_terms halves[2];
                for (uint32_t half = 0; half < 2; ++half) {
                    auto & local = *half_helpers[step.tile * 2 + half];
                    auto * part = ggml_view_2d(ctx0, cur, cur->ne[0], 256, cur->nb[1],
                            size_t(half * 256) * cur->nb[1]);
                    part = local.build_norm(part, model.layers[end].attn_norm, nullptr, LLM_NORM_RMS, end);
                    halves[half] = local.build_layer_attn_terms(part, half_pos[step.tile * 2 + half], sections, end);
                }
                cell.terms = { ggml_concat(ctx0, halves[0].q, halves[1].q, 2),
                               ggml_concat(ctx0, halves[0].k, halves[1].k, 2),
                               ggml_concat(ctx0, halves[0].v, halves[1].v, 2),
                               ggml_concat(ctx0, halves[0].gate, halves[1].gate, 1) };
            } else {
                cur = helper.build_norm(cur, model.layers[end].attn_norm, nullptr, LLM_NORM_RMS, end);
                cell.terms = helper.build_layer_attn_terms(cur, tile_pos[step.tile], sections, end);
            }
            const bool split_local = split_local_512;
            cell.packet = helper.build_attn_position_split_rpc_prepare(tile_inputs[step.tile].get(),
                    cell.terms.q, cell.terms.k, cell.terms.v, scale, end, tile_pos[step.tile], split_local);
            ggml_remote_attn_range_set_wavefront(cell.packet.range);
            if (split_local) {
                auto slice_first = [&](ggml_tensor * value) {
                    return ggml_cont(ctx0, ggml_view_3d(ctx0, value, value->ne[0], value->ne[1], 256,
                            value->nb[1], value->nb[2], 0));
                };
                auto & local = *half_helpers[step.tile * 2];
                cell.local_halves[0] = local.build_attn_position_split_rpc_prepare(
                        half_inputs[step.tile * 2].get(), slice_first(cell.terms.q),
                        slice_first(cell.terms.k), slice_first(cell.terms.v), scale, end,
                        half_pos[step.tile * 2], false, &cell.packet);
            }
            if (rpc_batch == 4) {
                size_t begin = si, end_si = si + 1;
                while (begin && execution[begin - 1].action == llama_wavefront::serving_step::phase::PREPARE) --begin;
                while (end_si < execution.size() && execution[end_si].action == llama_wavefront::serving_step::phase::PREPARE) ++end_si;
                ggml_remote_attn_range_set_cohort(cell.packet.range, uint32_t(end_si - begin), uint32_t(si - begin));
                if (begin == si) ++envelopes;
            } else {
                ++envelopes;
            }
            ++submissions;
            peak = std::max(peak, ++outstanding);
        } else {
            GGML_ASSERT(outstanding > 0 && cell.packet.range);
            ggml_tensor * cur = nullptr;
            if (params.wavefront_tile_size == 512) {
                ggml_tensor * shared_wait = nullptr;
                if (split_local_512) {
                    shared_wait = ggml_remote_attn_range_wait(ctx0, cell.packet.range);
                    ggml_backend_sched_set_tensor_backend(sched, shared_wait, cell.packet.wire_backend);
                    ggml_build_forward_expand(gf, shared_wait);
                } else {
                    cur = helper.build_attn_position_split_rpc_complete(cell.packet);
                }
                ggml_tensor * combined = nullptr;
                for (uint32_t half = 0; half < 2; ++half) {
                    auto & local = *half_helpers[step.tile * 2 + half];
                    if (split_local_512 && half == 1) {
                        auto slice_second = [&](ggml_tensor * value) {
                            return ggml_cont(ctx0, ggml_view_3d(ctx0, value, value->ne[0], value->ne[1], 256,
                                    value->nb[1], value->nb[2], size_t(256) * value->nb[2]));
                        };
                        cell.local_halves[half] = local.build_attn_position_split_rpc_prepare(
                                half_inputs[step.tile * 2 + half].get(), slice_second(cell.terms.q),
                                slice_second(cell.terms.k), slice_second(cell.terms.v), scale, end,
                                half_pos[step.tile * 2 + half], false, &cell.packet);
                    }
                    auto * part = split_local_512 ? local.build_attn_position_split_rpc_complete(
                            cell.local_halves[half], nullptr, shared_wait, half * 256) :
                            ggml_view_2d(ctx0, cur, cur->ne[0], 256, cur->nb[1], size_t(half * 256) * cur->nb[1]);
                    auto * gate = ggml_view_2d(ctx0, cell.terms.gate, cell.terms.gate->ne[0], 256,
                            cell.terms.gate->nb[1], size_t(half * 256) * cell.terms.gate->nb[1]);
                    part = local.build_layer_attn_finish(part, gate, end);
                    if (step.group + 1 != groups) {
                        auto * residual = ggml_view_2d(ctx0, cell.residual, cell.residual->ne[0], 256,
                                cell.residual->nb[1], size_t(half * 256) * cell.residual->nb[1]);
                        part = local.build_layer_finish(part, residual, end);
                    }
                    combined = combined ? ggml_concat(ctx0, combined, part, 1) : part;
                }
                cur = combined;
            } else {
                cur = helper.build_attn_position_split_rpc_complete(cell.packet);
                cur = helper.build_layer_attn_finish(cur, cell.terms.gate, end);
            }
            if (step.group + 1 == groups) {
                // The last layer has no successor tile task. Preserve the
                // baseline's parent-width final FFN and output-mask placement;
                // quantized matmul dispatch can depend on this width.
                terminal_attn[step.tile] = cur;
                terminal_residual[step.tile] = cell.residual;
            } else {
                if (params.wavefront_tile_size != 512) cur = helper.build_layer_finish(cur, cell.residual, end);
                activations[step.group + 1][step.tile] = cur;
            }
            ggml_build_forward_expand(gf, cur);
            --outstanding;
        }
    }
    GGML_ASSERT(outstanding == 0 && submissions == groups*tiles);
    ggml_tensor * cur = nullptr;
    bool final_masked = false;
    int64_t final_ffn_rows = 0;
    if (params.wavefront_tile_size == 256 || params.wavefront_tile_size == 512) {
        // Preserve every final FFN and normalization at N256. Concatenating
        // before the FFN would select parent-width GEMM kernels and defeat the contract.
        final_ffn_rows = 256;
        for (uint32_t t = 0; t < tiles; ++t) {
            GGML_ASSERT(terminal_attn[t] && terminal_residual[t]);
            GGML_ASSERT(terminal_attn[t]->ne[1] == params.wavefront_tile_size &&
                        terminal_residual[t]->ne[1] == params.wavefront_tile_size);
            for (uint32_t offset = 0; offset < params.wavefront_tile_size; offset += 256) {
                auto * attention = params.wavefront_tile_size == 256 ? terminal_attn[t] :
                        ggml_view_2d(ctx0, terminal_attn[t], terminal_attn[t]->ne[0], 256,
                                terminal_attn[t]->nb[1], size_t(offset) * terminal_attn[t]->nb[1]);
                auto * residual = params.wavefront_tile_size == 256 ? terminal_residual[t] :
                        ggml_view_2d(ctx0, terminal_residual[t], terminal_residual[t]->ne[0], 256,
                                terminal_residual[t]->nb[1], size_t(offset) * terminal_residual[t]->nb[1]);
                auto * tile = helpers[t]->build_layer_finish(attention, residual, n_layer - 1);
                GGML_ASSERT(tile->ne[1] == 256);
                tile = helpers[t]->build_norm(tile, model.output_norm, nullptr, LLM_NORM_RMS, -1);
                cur = cur ? ggml_concat(ctx0, cur, tile, 1) : tile;
            }
        }
    } else {
        cur = terminal_attn[0];
        auto * residual = terminal_residual[0];
        GGML_ASSERT(cur && residual);
        for (uint32_t t = 1; t < tiles; ++t) {
            GGML_ASSERT(terminal_attn[t] && terminal_residual[t]);
            cur = ggml_concat(ctx0, cur, terminal_attn[t], 1);
            residual = ggml_concat(ctx0, residual, terminal_residual[t], 1);
        }
        // Preserve the existing WF64/128 output-gather behavior.
        final_masked = out_ids && cparams.embeddings_nextn_masked;
        if (final_masked) {
            cur = ggml_get_rows(ctx0, cur, out_ids);
            residual = ggml_get_rows(ctx0, residual, out_ids);
        }
        final_ffn_rows = cur->ne[1];
        cur = build_layer_finish(cur, residual, n_layer - 1);
        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    }
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;
    if (n_outputs == 0 && !cparams.embeddings) { // see the WF128 branch above
        ggml_build_forward_expand(gf, cur);
        return;
    }
    if (out_ids && !cparams.embeddings_nextn_masked) cur = ggml_get_rows(ctx0, cur, out_ids);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;
    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
    LLAMA_LOG_INFO("RKVA wavefront graph: tile=%u tiles=%u groups=%u logical_rpc=%u envelopes=%u max_outstanding=%u parent_tokens=%u final_ffn_rows=%lld masked=%d\n",
            params.wavefront_tile_size, tiles, groups, submissions, envelopes, peak, ubatch.n_tokens,
            static_cast<long long>(final_ffn_rows), int(final_masked));
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph_base::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        qkv_mixed = ggml_cont_3d(ctx0, qkv_mixed, n_qkv, n_seq_tokens, n_seqs);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        z = ggml_cont_2d(ctx0, z, n_z, n_seq_tokens * n_seqs);
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph_base::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);

    // silu(gate) * normalized as one GLU op instead of a unary and a mul
    return ggml_swiglu_split(ctx0, gate, normalized);
}

ggml_tensor * llama_model_qwen35::graph_base::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // Apply MRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

llama_model_qwen35::graph::attention_terms llama_model_qwen35::graph::build_layer_attn_terms(
        ggml_tensor * cur, ggml_tensor * inp_pos, int * sections, int il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Positions are a shared graph input (il = -1 in cb): naming them once
    // keeps a stable, layer-independent identity for the fixture dump.
    cb(inp_pos, "inp_pos", -1);

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);
    // The RoPE below reassigns Kcur/Vcur and re-names those outputs "Kcur"/
    // "Vcur" too, leaving two distinct tensors with one name. Rename the
    // projection outputs while they are still in hand so the fixture dump can
    // tell pre-norm projection from post-RoPE without guessing.
    cb(Kcur, "Kproj", il);
    cb(Vcur, "Vproj", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    return { Qcur, Kcur, Vcur, gate };
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    auto terms = build_layer_attn_terms(cur, inp_pos, sections, il);
    auto * Qcur = terms.q;
    auto * Kcur = terms.k;
    auto * Vcur = terms.v;
    if ((Kcur->flags & GGML_TENSOR_FLAG_OUTPUT) && (Vcur->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        Kcur->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
        Vcur->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
        auto * capture_k = ggml_dup(ctx0, Kcur);
        auto * capture_v = ggml_dup(ctx0, Vcur);
        cb(capture_k, "rkva_ahead_k", il);
        cb(capture_v, "rkva_ahead_v", il);
        ggml_set_output(capture_k);
        ggml_set_output(capture_v);
        ggml_build_forward_expand(gf, capture_k);
        ggml_build_forward_expand(gf, capture_v);
    }
    const int64_t n_embd_head = hparams.n_embd_head_v();
    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    int full_attn_idx = 0;
    for (int l = 0; l < il; ++l) {
        if (model.hparams.has_kv(l) && !model.hparams.is_recr(l)) {
            ++full_attn_idx;
        }
    }

    const bool p_mode = cparams.kv_position_split_p != 0;
    const bool use_position_split = p_mode && use_position_split_attention(il);
    const bool is_remote = (cparams.remote_attn_enabled && backend_remote != nullptr &&
                            !p_mode &&
                            !use_position_split &&
                            full_attn_idx < cparams.remote_attn_layers);

    if (is_remote) {
        // Offload the full-attention core to the remote KV+attention server or local-split accelerator.
        // Qcur/Kcur/Vcur are post-norm, post-MRoPE and pre-WHT; the server owns
        // the KVarN rotation, record compression, precision tail, causal masking
        // and (for the rotated domain) the inverse WHT, returning the attention
        // output in the same domain as the local KVarN path. The gate sigmoid
        // and the wo projection below stay local on the CUDA device.
        // Scalar absolute position per token == first M-RoPE dimension. Pass
        // inp_pos directly (an INPUT tensor, not a VIEW) so the scheduler copies
        // it into the remote host buffer without creating a VIEW op the remote
        // backend would have to claim. The backend reads the first n_tokens i32
        // (M-RoPE layout is [dim][token], so dim 0 == ubatch.pos).
        cur = ggml_remote_attn(ctx0, Qcur, Kcur, Vcur, inp_pos, full_attn_idx, kq_scale,
                GGML_REMOTE_ATTN_DOMAIN_AUTO);
        // Pin to the CPU backend (PATH B): the op's compute runs the RPC/local dispatch there,
        // and the scheduler feeds/drains it with the proven CUDA<->CPU copies
        // (same mechanism as offload_kqv). backend_remote only owns the backend context.
        ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        cb(cur, "attn_remote", il);
    } else {
        // F3 position-split: dual-range attention (local CUDA/KVarN +
        // overflow Vulkan/Q4 + CUDA merge) owns backend placement internally.
        // Skip the local_split Vulkan pinning below, which would move the
        // CUDA merge/gate off-device. Gate/wo stay on CUDA after the merge.
        // Note: in P-mode the KVarN local store is always on CUDA (device
        // separation in create_memory), so local_split must stay off even
        // for below-P batches; otherwise Vulkan would run CUDA-resident FA.
        // use_position_split_attention() decides per batch (dual only for
        // overflow batches with local history).
        const bool local_split = !p_mode && !is_remote && cparams.local_attn_backend && full_attn_idx < cparams.remote_attn_layers;
        if (local_split) {
            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, Kcur);
            ggml_build_forward_expand(gf, Vcur);
        }
        const int first_attn_node = ggml_graph_n_nodes(gf);
        if (use_position_split) {
            cur = build_attn_position_split(inp, Qcur, Kcur, Vcur, kq_scale, il, inp_pos);
        } else {
            cur = build_attn(inp,
                        nullptr, nullptr, nullptr,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        }
        if (local_split) {
            ggml_build_forward_expand(gf, cur);
            auto * dev = ggml_backend_get_device(cparams.local_attn_backend);
            for (int i = first_attn_node; i < ggml_graph_n_nodes(gf); ++i) {
                auto * node = ggml_graph_node(gf, i);
                if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
                        node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
                        node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_KVARN_VIEW) {
                    continue;
                }
                if (!ggml_backend_dev_supports_op(dev, node)) {
                    throw std::runtime_error(format("local attention layer %d: %s does not support %s",
                        il, ggml_backend_dev_name(dev), ggml_op_name(node->op)));
                }
                ggml_backend_sched_set_tensor_backend(sched, node, cparams.local_attn_backend);
            }
            ggml_backend_sched_set_tensor_backend(sched, cur, cparams.local_attn_backend);
        }
        cb(cur, "attn_pregate", il);
    }

    return build_layer_attn_finish(cur, terms.gate, il);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_finish(
        ggml_tensor * cur, ggml_tensor * gate, int il) {
    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    // Local-split layers: the scheduler would otherwise extend the Vulkan split to the
    // gate ops and ship the whole Qcur_full (Q + gate) across the device boundary.
    // Keep them on the layer device so only Q/K/V go out and the attention result comes back.
    int full_attn_idx = 0;
    for (int l = 0; l < il; ++l) {
        if (hparams.has_kv(l) && !hparams.is_recr(l)) ++full_attn_idx;
    }
    const bool is_remote = cparams.remote_attn_enabled && backend_remote && cparams.kv_position_split_p == 0 &&
            full_attn_idx < cparams.remote_attn_layers;
    if (!is_remote && cparams.local_attn_backend && full_attn_idx < cparams.remote_attn_layers) {
        ggml_backend_dev_t layer_dev = model.dev_layer(il);
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
            if (ggml_backend_get_device(backend) == layer_dev) {
                ggml_backend_sched_set_tensor_backend(sched, gate, backend);
                ggml_backend_sched_set_tensor_backend(sched, gate_sigmoid, backend);
                ggml_backend_sched_set_tensor_backend(sched, cur, backend);
                break;
            }
        }
    }

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph_base::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        beta  = ggml_cont_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
        alpha = ggml_cont_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);

    ggml_tensor * beta_raw = beta;

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    cb(alpha, "alpha", il);

    // the fused GDN op can apply sigmoid / softplus itself; hand it the raw projections and
    // the activated nodes below only stay in the graph on paths that still need them
    // only where the fused op implements raw gates natively (CPU, Metal, CUDA/ROCm); other
    // backends would fall back to the CPU for the whole op, which costs more than the four launches
    static const bool raw_gates_disable = getenv("GGML_GDN_RAW_GATES_DISABLE") != nullptr;
    // the fused [beta | alpha] projection leaves alpha as a strided view; the raw-gate
    // path reshapes it and requires contiguous data, so keep the activated path there.
    // For prompt prefill (n_seq_tokens >= 64), keep the activated path to enable Tensor Core MMA.
    const bool raw_gates_shape_ok = !model.layers[il].ssm_beta_alpha_cat && n_seq_tokens < 64;
    if (!raw_gates_disable && raw_gates_shape_ok && gdn_raw_gates_dev_ok &&
        model.layers[il].ssm_dt && model.layers[il].ssm_dt->type == GGML_TYPE_F32 &&
        model.layers[il].ssm_a  && model.layers[il].ssm_a->type  == GGML_TYPE_F32) {
        gdn_raw_beta    = beta_raw;
        gdn_raw_alpha   = ggml_reshape_4d(ctx0, alpha, 1, num_v_heads, n_seq_tokens, n_seqs);
        gdn_raw_dt_bias = model.layers[il].ssm_dt;
        gdn_raw_a       = model.layers[il].ssm_a;
    } else {
        gdn_raw_beta = gdn_raw_alpha = gdn_raw_dt_bias = gdn_raw_a = nullptr;
    }

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    // ring path: read per-seq live state directly from the cache inside the
    // fused GDN op (rows mode) instead of a gather per layer.
    // GGML_GDN_STATE_GATHER=1 restores the legacy gathered path (A/B).
    // rows mode (the src[6] variant) is implemented on CPU and Metal only;
    // other GPU backends reject it in supports_op, which would silently move
    // the whole recurrent op to CPU -- keep the gathered form unless every
    // GPU device in the model is Metal.
    static const bool gdn_state_rows_env = getenv("GGML_GDN_STATE_GATHER") == nullptr;

    static const char * state_direct = std::getenv("GGML_GDN_CUDA_SINGLE_ROW");
    const bool single_row_decode = state_direct && std::atoi(state_direct) != 0 &&
        cparams.fused_gdn_ar && n_seq_tokens == 1 && n_seqs == 1 && mctx_cur->get_n_rs() == 1 &&
        !tile_chain && model.layers[il].ffn_gate && model.layers[il].ffn_gate->type == GGML_TYPE_PTQ1_0;
    const bool gdn_state_rows = gdn_state_rows_env && gdn_state_rows_dev_ok &&
        (cparams.n_rs_seq > 0 || single_row_decode);

    ggml_tensor * state;
    if (gdn_state_rows) {
        state = build_rs_cache_view(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
        cb(state, "state_cache_view", il);
    } else {
        state = tile_chain && tile_chain->gdn_commit ? tile_chain->gdn_commit :
                build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
        cb(state, "state_predelta", il);
    }

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);


    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il,
            gdn_state_rows ? inp->s_copy_main : nullptr);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph_base::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
        model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
        model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    const auto weights = model.mtp_weights_info();
    if (weights.managed && !weights.resident) {
        throw std::runtime_error("MTP weights are not resident");
    }
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = build_get_rows(tok_embd_w, inp->tokens);
        tok_embd = build_hadamard_inverse_embd(tok_embd_w, tok_embd);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    // A catch-up batch asks for no outputs: skip residual, dense FFN, head norm
    // and LM head once the KV cache updates from attention are scheduled.
    const bool kv_only = (n_outputs == 0) && !cparams.embeddings &&
                         (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    if (kv_only) {
        ggml_build_forward_expand(gf, cur);
        return;
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr, layer.ffn_up_s,
            layer.ffn_gate, nullptr, layer.ffn_gate_s,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur, head_s);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}
