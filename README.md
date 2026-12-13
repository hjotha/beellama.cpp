# hjotha's BeeLlama.cpp

![BeeLlama.cpp logo](beellama.jpg)

BeeLlama.cpp (or just Bee) is a performance-focused llama.cpp fork for squeezing more speed and context out of local GGUF inference. It adds variance-normalized KV-cache quantization (KVarN), KV cache precision tail for recent tokens, low-bit cache types, adaptive draft control for speculative decoding, reasoning-loop protection, and more.

This repository combines [Anbeeld's BeeLlama](https://github.com/Anbeeld/beellama.cpp), the serving and memory-management extensions from [hjotha/llama.cpp](https://github.com/hjotha/llama.cpp), and PrismML/Bonsai weight-format support. The inventory below describes this fork's development branch **`main`**; the repository's `master` branch and upstream release packages can contain older code. Enabled features depend on the model, build backend and launch options. Experimental paths and historical measurements are identified separately below.

> Not quite a pegasus, but close enough.

[![Support my work!](https://anbeeld.com/images/support.jpg)](https://anbeeld.com/support)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

## Xbox Series S|X

The Xbox app, D3D12/RKVA backend and UWP packaging are maintained in this repository and compile the same BeeLlama core, rather than a separate nested fork. The app includes a dashboard, local GGUF inference and an RKVA attention server for a PC client. The unified build also has an optional ONNX Runtime/DirectML backend.

The RKVA path can store a long-context overflow on Xbox while the PC retains model weights, recurrent state and the local attention prefix. This is separate from running an entire model on the console. D3D12 includes reference and optimized Wave64 row-lane kernels for several standard/KVarN formats, plus experimental SAW-INT4/OSCAR-INT2 work; a shader's presence does not establish end-to-end support for every host cache setting.

See [split attention and RKVA](#split-attention-and-xbox-rkva) below and [tools/xbox/README.md](tools/xbox/README.md) for the Windows SDK/build prerequisites, host tests, packaging and migration from xllama. The build script supports iterative and full Release builds. In-place updates must preserve package identity and the existing signing certificate; uninstalling the app removes its LocalState data. A successful package build alone is not a console runtime qualification.

## Fork Features

- **Variance-normalized KV-cache quantization (KVarN)**: provides higher precision at similar memory costs. Independent K and V bit widths at `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, and `kvarn8`, set with `--cache-type-k` and `--cache-type-v`. Supports 64-, 128-, 256-, and 512-dimensional K/V heads.
- **KV cache precision tail**: keep most of the KV cache quantized while storing recent tokens in F16/BF16, enabled with `--kv-tail-tokens`. A single global softmax merges the quantized body and the precision tail under FlashAttention, without materializing the whole cache.
- **Sinkhorn-normalized quantization (SINQ)**: improves model quality using existing GGUF quantization recipes. Adding SINQ to Bartowski's [Qwen 3.5 9B](https://huggingface.co/Anbeeld/Qwen3.5-9B-GGUF-Bartowski-SINQ) and [Qwen 3.8 27B](https://huggingface.co/Anbeeld/Qwen3.8-27B-GGUF-Bartowski-SINQ) recipes resulted in up to 45% lower mean KLD.
- **Standard low-bit KV cache types**: `q2_0`, `q2_1`, `q3_0`, `q3_1`, `q6_0`, and `q6_1`, usable for either target or draft caches alongside the upstream `q4`/`q5`/`q8` types.
- **KVarN for speculative decoding**: compress supported owned MTP, DFlash, EAGLE3, and non-MLA DSpark caches independently of the target with `--spec-draft-type-k` and `--spec-draft-type-v`.
- **Independent draft micro-batch sizing**: `--spec-draft-n-ubatch` controls the draft context separately. Omitted means automatic sizing with a floor of 128; `0` inherits the target ubatch. Smaller draft workspaces can save VRAM; measure the throughput trade-off for the selected drafter.
- **Adaptive draft-max for DFlash**: adjusts the active DFlash draft horizon at runtime instead of using a fixed `--spec-draft-n-max`, comparing speculative throughput against a no-spec baseline.
- **Reasoning-loop protection and realtime control**: detect repeated hidden reasoning, stop or close it, and let opted-in clients end reasoning through a live control request.
- **INI model presets and KLD tooling**: configure reusable model profiles and compare logits, perplexity and cache quality at the actual serving batch/ubatch.
- **PrismML/Bonsai weights**: PQ2_0/PTQ1_0, folded Hadamard/FWHT execution and compatible MTP/DFlash integration.
- **Split attention across devices**: whole-layer local Vulkan/TCP offload, position-split CUDA prefixes with Vulkan/Xbox overflow, independent companion formats, and capability-negotiated upload/activation transport.
- **Experimental native Xbox overflow**: KVarN4 record/stage/tail transport, native Q4/Q8 bulk routes, SAW-INT4 host/console integration, bounded rollback and opt-in paired snapshots. OSCAR-INT2 is still incomplete in the host route.
- **DFlash multi-device experiments**: explicit target-feature exchange, optional prefetch, and an auxiliary shadow drafter alongside MTP, with observation as the default.
- **Serving extensions from this fork**: adaptive resident contexts, unified disk snapshots, cross-tier q4_0-to-KVarN conversion, CUDA recovery, paged KV/SnapKV and AMD/NVIDIA power controls, detailed below.

## Feature catalog (what this fork supports)

A dense inventory for agents and users. Exact option names live in [common/arg.cpp](common/arg.cpp) and [docs/beellama-args.md](docs/beellama-args.md); this list exists so that a capability is visible before reading the parser.

### Models

- **173 architecture drivers** in [src/models](src/models), including Qwen2/2.5/3/3-MoE/3.5/3-Next/4-Exp/4 (dense and MoE), Qwen2-VL/3-VL, DeepSeek-V2/V3/3.2/V4/V4.1, GLM4/4-MoE/5-Next, Llama/3/4, Mistral 3/4/Large-4, Gemma 2/3/3n/4 (+assistant/embedding), Cohere2/2-MoE, DBRX, Jamba, Falcon/Falcon-H1, Mamba/Mamba2, RWKV6/7, Nemotron/H, OLMoE/OLMo2, ArrowMoe, BailingMoE2/3, Hunyuan (dense/MoE/VL), Exaone (dense/4/MoE), Granite (dense/MoE/hybrid/SWA/switch), Phi2/3, MiniCPM3, Kimi-K3/Linear, MiniMax-01/M2/M3, Seed-OSS, PLaMo, LFM2/3, Grok, DSpark, Eagle3, DFlash, Gemma embedding, BERT family (ModernBERT, Jina, Nomic, Neo, EuroBERT), OCR (DeepSeek-OCR, PaddleOCR), TTS (Qwen3-TTS, PocketTTS, WavTokenizer, Fish/Spark), `llada`/`llada-moe`, `bitnet`, and more.
- **Qwen4** uses the existing `qwen4exp` GGUF architecture with the `qwen4` tokenizer. Conversion also accepts `tokenizer-compat/`. For Qwen4-35B-A3B, the [chat template](models/templates/Qwen4-35B-A3B.jinja) supports compact reasoning and tool calls.
- **Vision/multimodal** through `mtmd` (Qwen2-VL, Qwen3-VL, Gemma3, MiniCPM-V, LLaVA-style CLIP/projectors, DeepSeek-OCR, Hunyuan-VL, InternVL-style).

### Weight formats

- Standard GGUF quants (Q2_K…Q8_0, IQ1_S…IQ4_XS, MXFP4, NVFP4) plus fork types `Q1_0`, `Q2_0`, `Q2_0S`, `PQ2_0`, `PTQ1_0`, `Q2_1`, `Q3_0`, `Q3_1`, `Q6_0`, `Q6_1`.
- **EXL3** tensors, **PrismML/Bonsai** (`PQ2_0`/`PTQ1_0`) with folded Hadamard/FWHT execution.
- **SINQ-conditioned** GGUF/IQ files (`--sinq-*`, see [docs/sinq.md](docs/sinq.md)) — these require BeeLlama.
- `--hf-repo`/`--hf-file` and `--model-url` downloads, including **stream-to-VRAM** (`--hf-stream-vram`, `--hf-stream-disk-mode`, `--hf-stream-chunk-mb`, `--hf-download-threads`).

### KV cache

- **Types** (`--cache-type-k/-v`): `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`, `q6_0`, `q6_1`, `q3_0`, `q3_1`, `q2_0`, `q2_1`, `saw_int4`, `tqnc_k`/`tqnc_v` (TurboQuant NC), and **KVarN** `kvarn2`…`kvarn8` with independent K/V widths, 64/128/256/512-dim heads, SWA overrides (`--cache-type-k-swa`, `--cache-type-v-swa`) and `--kvarn-window-chunk`.
- **Precision tail** for quantized caches: `--kv-tail-tokens` (`N`, `N0,N1`, `full=N,swa=N`, `auto`, `none`) and `--kv-tail-type` (`f16`/`bf16`).
- **Placement and growth**: `--kv-offload`/`--no-kv-offload`, `--kv-unified`/`--kv-unified-per-slot`, `--kv-position-split-p`, `--kv-paged` (+ `--kv-paged-admission-blocks`, `--kv-paged-dynamic`, `--kv-paged-prealloc-max`, `--kv-paged-watermark`, `--paged-attn-cuda`), SnapKV (`--snapkv`, `--snapkv-budget-blocks`, `--snapkv-pinned`, `--snapkv-recent`, `--snapkv-retention`), `--swa-checkpoints`, `--swa-full`, `--kv-block-size`, `--kv-mean-center`.
- **Draft-owned caches**: `--spec-draft-type-k/-v`, `--spec-draft-kvarn-window-chunk`, plus the 7 context-size tiers (`-short/-s`, `-m`, `-l`, `-xl`, `-xxl`, `-xxxl`, `-long/-xlong/-xxlong/-xxxlong`) for cache type, draft depth and `p-min`.

### Speculative decoding

- **Types** (`--spec-type`, repeatable): `draft-simple`, `draft-dflash` (DFlash1/DFlash2, incl. Qwen3.5/4-Exp target-feature capture), `draft-mtp` (Qwen MTP sidecars and shared Gemma 4 MTP), `draft-eagle3`, `draft-dspark`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`.
- **Drafter placement**: `--spec-draft-ngl`, `--spec-draft-ncmoe`/`--spec-draft-n-cpu-moe`, `--spec-draft-cpu-moe`, CPU masks (`--spec-draft-cpu-mask`, `-batch`, `--spec-draft-cpu-range`, `-batch`, `--spec-draft-cpu-strict`, `-batch`), `--spec-draft-device`, `--spec-draft-override-tensor`, `--spec-draft-threads`, `--spec-draft-ubatch-size`/`--spec-draft-n-ubatch`, `--spec-draft-no-op-offload`.
- **Scheduling and profit control**: `--spec-draft-n-max`/`-n-min`, per-tier `--spec-draft-n-max-*` and `--spec-draft-p-min-*`, `--spec-draft-p-split`, `--spec-draft-prio`/`-batch`, `--spec-draft-poll`/`-batch`, `--spec-dm-controller` and its `--spec-dm-profit-*` knobs (adaptive draft depth from measured profit), `--spec-draft-backend-sampling`, `--spec-default`.
- **DFlash2 extras**: local split (`--spec-draft-local-split`, `--spec-draft-local-prefetch`), Xbox RPC capture (`DFLASH_XBOX_RPC` and its env family), shadow/auxiliary drafter (`--spec-draft-shadow-model`, `-ngl`, `-device`, `-n-max`, `-p-min`).
- **DFlash2 CUDA prefill**: `LLAMA_DFLASH2_PREFILL_D2D=1` opts into device-to-device target-feature transfer for local, single-slot Qwen4Exp DFlash2 when both models use the same CUDA device. It copies live target-graph taps into the drafter input. Unsupported batches or placements use host extraction.
- **N-gram tuning**: `--spec-ngram-*` (sizes, min hits, mod match length) and `--spec-synth-len`/`--spec-synth-rates` for synthetic probing.

### MoE placement and expert cache

- Static placement: `--n-cpu-moe`/`--cpu-moe`, `--cpu-moe-draft`, `--moe-host-pinned`/`--no-moe-host-pinned`.
- **Expert cache in VRAM** (`--moe-cache-mib N`, `-1` = auto-sized from free device memory) with an SLRU, complete-group admission for large prefill batches, an optional immutable device map, upload overlap and a pinned ring. Tuning via environment: `LLAMA_MOE_CACHE_PREFILL`, `LLAMA_MOE_MAP_DEVICE`, `LLAMA_MOE_UPLOAD_OVERLAP`, `LLAMA_MOE_PINNED_RING`, `LLAMA_MOE_CACHE_PARTIAL_PREFILL` (partial-group admission for prefill; default off).
- **Fused expert GEMM**: `LLAMA_MMQ_GATE_UP_SHARED_Q8=1` shares expert routing and the Q8_1 activation between adjacent gate/up MMQ pairs (Q2_0/IQ3_S; bit-exact, default off). `LLAMA_MMQ_GATE_UP_GLU=1` fuses gate, up and GLU for supported Q2_0 shapes (default off). On SM80, `GGML_CUDA_MMQ_SM80_Q2_DOWN_K_OUTER=1` reduces register pressure for the compact Flash-Next Q2_0 down projection when `GGML_CUDA_MMQ_SM80_Q2_DOWN_COMPACT=1` is also active. The [A100 recipes](docs/agent-reports/strata-parity-status-20261122.md#3-recipes-a100-40g) document the measured prefill and DFlash2 settings.
- **Compact expert down grid**: `GGML_CUDA_MMQ_SM80_Q2_DOWN_COMPACT=1` enables the experimental Flash-Next Q2_0 routed down projection on SM80 (default off). The [A100-80G results](advisor-plans/004-strata-prefill-baseline.md#variante-sm80-com-grade-compacta) record a 9.23% prefill gain on 28,547 tokens with identical output hashes.
- **Ada IQ MoE tiling**: `GGML_CUDA_MMQ_ADA_IQ_TYPICAL_MOE=1` uses twice the mean expert occupancy for routed IQ2_XXS, IQ2_S, IQ3_XXS and IQ4_XS MMQ batches of at least 128 tokens on SM89 (default off). The [RTX 4070 comparison](advisor-plans/004-strata-prefill-baseline.md#qwen36-na-rtx-4070-com-o-main-atual) records the Qwen3.6 prefill result.
- **Single-tile radix top-k**: `GGML_CUDA_TOP_K_RADIX_ONE_TILE=1` enables the experimental CUDA path for 512 picks from 1,025–4,096 scores per row on SM80 and SM89 (default off). The [RTX 4070 results](advisor-plans/004-strata-prefill-baseline.md#top-k-radix-de-um-tile) cover kernel latency and output parity.

### Loading, memory and long context

- Fit and load: `--fit`, `--fit-ctx`, `--fit-target`, `--fit-print`, `--lazy-mode`, `--load-mode` (`auto`/`none`/`mmap`/`mlock`/`mmap+mlock`/`dio`), `--cache-ram`.
- **Adaptive context and disk restore**: `--adaptive-target`, `--adaptive-decay`, `--adaptive-direct-pure-disk-restore`, `--native-snapshot-auto-save`/`-auto-restore`, `--rkva-disk-snapshots`.
- **Overflow**: `--ovf-cont-kv`, `--ovf-packed-view`, `--ovf-qwht-cuda`, `--ovf-tail-local-cuda` (+ `--no-ovf-*`), for keeping a long prefix in a packed overflow tier.
- **Remote/split attention**: `--remote-attn`, `--remote-attn-layers`, `--remote-attn-format`, `--remote-attn-wire-format`, `--remote-attn-upload-format`, `--remote-attn-activation-format`, `--remote-attn-cache-type-k/-v`, `--remote-attn-min-context`, `--remote-attn-prefill`, `--remote-attn-stats`, `--remote-attn-cuda-reserve`, `--remote-attn-vulkan-reserve` (TCP/Vulkan/Xbox RKVA companion).

### Serving and state

- OpenAI-compatible `llama-server`, `llama-cli`, `llama-bench`, `llama-perplexity`, `llama-quantize`, `llama-imatrix`, `llama-gemma3-cli`, `llama-llava-cli`, `llama-minicpmv-cli`, etc.
- **Router mode**: `--models-preset`, `--models-dir`, `--models-max`, `--models-autoload`, `--models-memory-margin` (multi-model server with LRU eviction).
- **INI presets**: `--models-preset PATH` sections with reusable arguments for the router ([docs/preset.md](docs/preset.md)).
- **Slot disk cache**: `--slot-save-path`, `--slot-save-auto`, `--slot-save-block`, `--slot-save-max-count`, `--slot-save-max-mb`, `--slot-save-split-prefix`.
- **Native snapshots** (`--native-snapshot-*`), RKVA disk snapshots, conversation cache (`--cache-ram`), `--metrics`, `--slots`.
- **Reasoning loop guard** and the opted-in realtime `/v1/chat/completions/control` endpoint ([docs/beellama-features.md](docs/beellama-features.md)).
- Keep-reasoning, autoparser (tool-call parsing presets) and vision offload (`--vision on|off|gpu|cpu`).

### Compute and diagnostics

- CUDA builds with FlashAttention, KVarN direct attention, QSA/lightning indexer (Qwen3.5/4-Exp sparse attention), GDN/DeltaNet hybrids, EXL3 MMA, MMQ/MMVQ, CUDA graphs with recovery and chunking, PDL, batch-invariant mode.
- Environment knobs (selection): `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_GRAPH_MIN_STABLE_CALLS`, `GGML_CUDA_GRAPH_CHUNK_SIZE`, `GGML_CUDA_GRAPH_RECOVERY_HEADROOM_MB`, `GGML_CUDA_MMQ_J_MAX`, `GGML_CUDA_MMQ_PREC`, `GGML_CUDA_PDL`, `GGML_CUDA_BATCH_INVARIANT`, `GGML_CUDA_EXL3_MMA`, `GGML_CUDA_GDN_SEGMENTED`, `GGML_CUDA_GDN_PREFIX_MMA`, `GGML_HOPPER_Q1_DISABLE`, `GGML_METAL_FUSE_GATHER_MV`, `GGML_KVARN_PROFILE`, `GGML_KVARN_WINDOW_CHUNK`, `GGML_RKVA_*`.
- **Profiling**: `LLAMA_PREFILL_PROFILE=1` (`[PREFILL …]`, needs `-lv 4`), `LLAMA_GRAPH_PREP_PROFILE=1` (`[GRAPHPREP]`), `LLAMA_OP_PROFILE=1` (host submit time per op), `LLAMA_OP_PROFILE_GPU=1` (per-node CUDA-event GPU time, `[OP GPU]`), `GGML_RKVA_TRACE_FILE`, `GGML_SCHED_SPLIT_TIMING`, `GGML_SCHED_SPLIT_SPAN`, `LLAMA_KVARN_PROFILE`, `LLAMA_QSA_FA_TRACE`, `LLAMA_PLE_PREFETCH_TRACE`.
- **KLD/quality**: `llama-perplexity` KLD with `--ppl-full`, forced-token KL, cache-quality comparisons at the serving batch/ubatch.

### Backends and platforms

- CPU (AVX2/AVX-512, NEON, RVV; s390x and RISC-V build notes in `docs/`), CUDA (sm_60 through sm_121a, Hopper/GB10/Ada specializations), HIP/ROCm, Vulkan (incl. KVarN shaders and shared-memory limits), SYCL, Metal, D3D12/Xbox UWP, Android.
- Xbox Series S|X app and RKVA attention server in [tools/xbox](tools/xbox).

### Known limitations (2026-11)

- `--parallel 1` is currently required for the 32k DFlash2 recipe on a 40 GB A100 (the recurrent-state buffer grows ~32× with 4 slots).
- The A100-40G Q2_0 prefill recipe uses `-ub 2048` with expert caching. With the cache enabled, `-ub 4096` exhausted VRAM while reserving a roughly 2.2 GiB graph buffer.
- The hybrid RPC prefix-state fixture builds and remains disabled while its SWA and exact-tail expectations are revised.

The [Bee feature guide](docs/beellama-features.md) and [argument reference](docs/beellama-args.md) cover the inherited Bee controls. For the newer fork extensions below, consult the linked implementation guides and the current [argument parser](common/arg.cpp); older documents can describe an earlier compatibility envelope.

## About this fork

The combined fork adds resident adaptive MTP profiles, context-based routing, shared prompt snapshots and KV conversion, automatic disk prompt/KV persistence, CUDA memory recovery, NVIDIA and AMDGPU governors, Ryzen APU TDP control, PrismML/Bonsai quantization and experimental paged KV/SnapKV serving. These are selectable capabilities, not a claim that every combination is supported.

Standard llama.cpp tools remain available: local CLI/chat, GGUF conversion and quantization, benchmarking, perplexity/KLD evaluation, and a web UI. The [HTTP server](tools/server/README.md) provides streaming chat/completions, Responses and Anthropic Messages compatibility, embeddings, reranking, infill, tokenization, templates, model routing, slots and Prometheus metrics. Multimodal inputs, tool calling, structured output/grammars and LoRA depend on the selected model/template and serving mode. See [model implementations](src/models), [conversion tools](convert_hf_to_gguf.py), [quantization](tools/quantize/README.md) and [multimodal tools](tools/mtmd/README.md).

- [PrismML, Bonsai and calibration](#prismml-bonsai-and-calibration)
- [Bee cache and generation controls](#bee-cache-and-generation-controls)
- [Split attention and Xbox RKVA](#split-attention-and-xbox-rkva)
- [Verified Qwen3.5 deployment](#verified-qwen35-deployment-2026-09-20)
- [Adaptive context and cache reuse](#adaptive-context-with-resident-weights)
- [Automatic disk prompt cache](#automatic-disk-prompt-cache)
- [Native overflow snapshots](#native-overflow-snapshots-and-recovery)
- [Router mode](#context-based-router-mode)
- [CUDA, NVIDIA, AMDGPU and Ryzen controls](#cuda-memory-recovery-and-gpu-governors)
- [Paged KV, SnapKV and speculation](#paged-kv-snapkv-and-other-speculation)
- [Validation and limitations](#validation-and-operational-history)

### PrismML, Bonsai and calibration

| Capability | Implemented behavior |
| --- | --- |
| Prism quantized weights | `PQ2_0` uses 128-weight blocks at 2.125 bits/weight; `PTQ1_0` packs ternary weights in base 3 at 1.75 bits/weight. These are model-weight formats, distinct from Bee's low-bit KV cache types. |
| CPU and CUDA paths | Quantization/dequantization, row access and matrix/vector kernels are integrated with GGUF model loading. Availability and speed depend on hardware and the built kernels. |
| Hadamard/FWHT | Reads `prism.hadamard.*` metadata and applies the corresponding activation transforms for folded weights, including wide FWHT kernels and shared transforms. |
| Bonsai speculation | MTP embedding transforms account for the target's Hadamard rotation. DFlash graph construction handles rotated target embeddings/output heads and encoder input width. A compatible drafter is still required. |
| Vulkan integration | Includes PTQ1_0 dequantization, row access/matvec and FWHT pipeline support. Commit `2089183b7` fixes the missing PTQ1 `get_dm` helper and FWHT pipeline state. This does not claim PQ2_0 Vulkan parity or a full Bonsai Vulkan validation. |
| Other backends | Metal contains Prism quantization/FWHT implementations, but this integration was not validated on Apple hardware in this README update. |
| Q4 K-cache calibration | `--kv-mean-center bias.gguf` subtracts a precomputed per-head/channel K bias before q4_0 cache quantization. Generate it with `llama-kv-mean-center`, using matching model/cache rotation settings. |

The mean-centering feature supports standard-attention caches, including supported SWA/hybrid attention layouts; it requires `--cache-type-k q4_0` and does not cover recurrent-only or MLA/DSA memory. The bias file records the calibration basis and incompatible bases are rejected. See [mean-centering](docs/kv-mean-center.md) and its [calibration tool](tools/kv-mean-center/README.md).

Sources: [quantization types](ggml/include/ggml.h), [Qwen3.5 graph](src/models/qwen35.cpp), [DFlash graph](src/models/dflash.cpp), [Vulkan backend](ggml/src/ggml-vulkan/ggml-vulkan.cpp) and the [Prism integration record](docs/prismml-integration.md). The record's original Vulkan build failure predates `2089183b7`; its claim that Vulkan support is absent is historical. Its backend and benchmark notes are not a fresh cross-platform qualification.

### Bee cache and generation controls

- **KVarN:** independent K/V widths `kvarn2/3/4/5/6/8`, group transforms/normalization, exact sink/suffix and native CPU/CUDA/HIP/Vulkan attention where supported. Vulkan direct attention requires shader Int64 and buffer-device-address support; 64-dimensional K/V heads are qualified on CPU/CUDA, not Vulkan. SWA precision can be overridden with paired `--cache-type-k-swa` / `--cache-type-v-swa`.
- **Exact precision tail:** `--kv-tail-tokens` accepts a count, `auto`, group lists or role mappings such as `full=1024,swa=1024`; `--kv-tail-type` chooses `f16` or `bf16`. Standard caches default to no tail and BF16 when enabled. KVarN retains its intrinsic exact suffix of up to 128 tokens even at `0`, defaults to F16, and rounds positive lengths to 128-token groups. Experimental SAW-INT4 and TurboQuant NC tails support only F16 with 128 or 256 tokens on the local CUDA Qwen35 GQA24/4 path, one non-unified sequence, no SWA, position split or speculative rollback. Target tail settings are not inherited by draft contexts.
- **Draft-owned KVarN:** independent `--spec-draft-type-k` / `--spec-draft-type-v` are runtime-qualified on CUDA for draft-simple, EAGLE3, allowed MTP models, DFlash1/2 and non-MLA DSpark. Qualified CUDA DFlash1/2 non-causal dense-K/V layers consume compressed records directly; unsupported shapes, multi-stream SWA and non-MLA DSpark use materialized attention. Shared Gemma 4 MTP uses the target cache; unsupported MTP/MLA layouts and n-gram modes reject independent draft KVarN. HIP/Vulkan DFlash-family draft KVarN remains unqualified.
- **CUDA prefill workspace:** `--kvarn-window-chunk N` (or `GGML_KVARN_WINDOW_CHUNK`) requests a transient materialization window (default 65,536 tokens), capped by active KV length and available VRAM. The owned draft context has a separate `--spec-draft-kvarn-window-chunk` setting (default 2,048). These control temporary workspace, not persistent context capacity or cache precision. Smaller windows can change floating-point reduction order, so record both settings in KLD comparisons.
- **Shared KV capacity:** `--kv-unified-per-slot N` sets a per-slot context limit; without an explicit `--ctx-size`, the shared pool is sized to `parallel * N`. This is separate from paged KV and is rejected by adaptive resident mode.
- **DFlash profit controller:** `--spec-dm-controller profit|off` adjusts draft depth using observed speculative throughput against a no-spec baseline. Use `--spec-type draft-dflash` with a compatible `--spec-draft-model`; DFlash2 and LiliCorr keep their fixed trained block and disable this adaptive controller. The bare `dflash` alias is not supported.
- **Reasoning loop guard:** `--reasoning-loop-guard force-close|stop|off` defaults to `force-close`; token/window/coverage/period/intervention settings tune it. Force-close needs a chat template with a usable reasoning-end sequence.
- **Realtime reasoning control:** opt in with request JSON `"reasoning_control": true`, then send `{"id":"chatcmpl-...","action":"reasoning_end"}` to `POST /v1/chat/completions/control` while that completion is running. It is not a general edit endpoint.
- **Presets and quality measurement:** INI model profiles support startup/loading policies and `POST /models/reload`. `llama-perplexity --save-all-logits FILE` and `--kl-divergence-base FILE --kl-divergence` compare against a saved baseline; use the same corpus, context, batch and ubatch.
- **Observability:** cache/tail statistics distinguish prefix matches, planned/reprocessed tokens, cache source/reason and tail allocation. Server metrics and slot endpoints complement benchmark/KLD tools. `llama-bench --kv-memory` adds synchronized KV-component/device-allocation checkpoints; use a separate run for speed comparisons because instrumentation adds synchronization. Requested/effective tails and native/fallback route counters help identify which path actually ran.

See the [argument reference](docs/beellama-args.md), [feature guide](docs/beellama-features.md), [presets](docs/preset.md) and [speculation implementation](common/speculative.cpp). Some inherited feature-guide text still describes draft KVarN as MTP-only; the current route qualifications above reflect the newer implementation. Historical Bee TurboQuant/TCQ formats, DDTree and CopySpec remain removed; experimental TurboQuant NC below is a distinct implementation, not a restoration of the old cache aliases.

### Split attention and Xbox RKVA

There are two placement modes:

- **Whole layers:** selected full-attention KV caches and attention operations run on another backend. `--remote-attn vulkan:0` uses the local Vulkan scheduler; `--remote-attn HOST:PORT` uses the RKVA TCP protocol. Target weights, Q/K/V projections, RoPE, gates, FFN and Qwen35 recurrent state stay on the model device.
- **Token positions:** `--kv-position-split-p P` keeps `[0,P)` on CUDA and puts `[P,C)` on Vulkan or RKVA, where `C` is the active context capacity. `P` must be a positive multiple of 256 and smaller than `C`. Local and overflow attention are merged using their log-sum-exp normalizers, preserving the global softmax rather than averaging outputs.

| Option | Behavior |
| --- | --- |
| `--remote-attn HOST:PORT\|vulkan[:DEV]\|local` | Select TCP or local Vulkan attention; omitted means disabled. `local` is the local Vulkan selector, not a network relay. |
| `--remote-attn-layers auto\|full\|N` | Automatic placement, every full-attention layer, or the first N full-attention layers. Automatic placement considers available memory and headroom. |
| `--remote-attn-min-context N` | Enable only at adaptive profile capacities at least N; default `0`. A smaller pure-local tier need not construct an RPC context. |
| `--remote-attn-cache-type-k TYPE`, `--remote-attn-cache-type-v TYPE` | Select remote companion storage independently of the local cache; supply K and V overrides together. Parser accepts `f16`, `q4_0`, `q5_0`, `q6_0`, `q8_0`; actual backend/path support is narrower. F16 requires TCP position splitting. |
| `--remote-attn-upload-format FORMAT` | Alias of `--remote-attn-format`; selects K/V upload representation (`kvarn4`, `f16`, `f32`, `q4_0`, `q8_0`, experimental `saw_int4` or `turboquant_nc`, with their documented aliases). This is distinct from activation wire precision. |
| `--remote-attn-wire-format f16\|fp8\|fp8_e4m3fn\|auto` | Q upload / OUT download precision. The ordinary default is F16; `fp8` selects E5M2. Experimental E4M3FN requires explicitly selected KVarN4 TCP position split and a v3 peer advertising its capability; incompatible requests fail instead of silently falling back. Q rounds directly to E4, OUT through F16 first, and LSE stays F32. FP8 can change numerical results. |
| `--split-attn-cuda-reserve SIZE` | CUDA auto-placement headroom, also named `--remote-attn-cuda-reserve`. The audited source initializes **650 MiB**, although its help text still says 350M; set it explicitly when reproducing placement. |
| `--remote-attn-vulkan-reserve SIZE` | Vulkan mixed-cache compute/workspace headroom; source default **512 MiB**. Reserves are placement margins, not extra usable VRAM. |
| `--remote-attn-prefill remote\|migrate` | `remote` computes attention on the selected backend. `migrate` is **in-process Vulkan only**: it prefills on CUDA, mirrors KVarN records asynchronously and hands off decode. It requires single-slot, target-only, non-SWA KVarN, and the full prefill cache must fit CUDA; TCP rejects this mode. |
| `--remote-attn-stats` | Log calls, bytes and RPC/kernel timing, including p50/p95 counters. |

TCP position splitting is for a single contiguous, causal, unshifted Qwen35 dense text sequence. KVarN prefixes remain supported; standard local Q4_0/Q5_0/Q6_0/Q8_0/F16 prefixes and experimental paired SAW-INT4 or TurboQuant NC prefixes can be selected independently of the remote companion. Mixed-format configuration requires one non-unified, non-paged target slot, FlashAttention, KV offload, `--remote-attn-prefill remote` and `--kv-tail-tokens 0`. KVarN retains its intrinsic tail; custom SAW/NC F16 tails are local only and reject remote split. The documented TCP standard companions are matching K/V Q4_0, Q8_0 or F16. IQ4_NL is a local general-purpose cache type but is not in the accepted standard-prefix set for this mixed override path. SWA, attention sinks, ALiBi and softcap are outside that envelope. Only one active RPC context per process is qualified. The example below is target-only; native speculative rollback has additional negotiation requirements.

```sh
# Requires a compatible running RKVA server; adjust capacities to model/hardware.
./build/bin/llama-server -m /path/to/model.gguf \
  --device CUDA0 --gpu-layers 99 --ctx-size 16384 \
  --batch-size 256 --ubatch-size 256 --parallel 1 \
  --flash-attn on --fit off --load-mode none --no-context-shift \
  --cache-type-k kvarn4 --cache-type-v kvarn4 \
  --spec-draft-n-max 0 --kv-position-split-p 8192 \
  --remote-attn xbox-host:50054 --remote-attn-layers full \
  --remote-attn-cache-type-k q4_0 --remote-attn-cache-type-v q4_0 \
  --rkva-range-storage q4_0 --remote-attn-stats
```

The host keeps a CPU checkpoint/resynchronization companion and normally uploads only newly appended overflow rows. The prefix is not sent to the range cache. A restore or rewind invalidates remote coverage and resynchronizes before reuse. Creating a split context can connect and reserve memory before the first overflow token; no range-attention RPC is needed below `P`. Use a trusted private network for RKVA TCP; these examples do not provide an authenticated public inference service.

**Formats and native paths.** Cache format, on-wire format, console layout and kernel choice are separate settings. Check the negotiated layout and runtime logs, not just accepted command-line spelling.

| Path | Implemented scope / limitation |
| --- | --- |
| Standard Q4_0/Q8_0/F16 overflow | Packed or F16 transport, CPU companion, incremental upload and OUT/LSE merge. Expanding a Q4/Q8 companion to F16 does not recover original projection precision. An original-F16 comparison must use an F16 companion. |
| Native KVarN4 | Opt in with `GGML_RKVA_NATIVE_KVARN4_EXPERIMENTAL=1` and `--rkva-range-storage kvarn4`. Uses original projected K/V to produce canonical records, rotated stage rows and an original-domain exact tail. Q4/Q8 bookkeeping is not its quantization source. Requires the negotiated descriptor/capabilities; see the [native KVarN guide](docs/xbox-native-kvarn4-experimental.md). |
| Native bulk Q4_0/Q8_0 | Dedicated producers and negotiated layouts 4/5, FP8 activation transport and optional local/remote overlap. They are distinct from standard synchronous range transport and do not inherit KVarN's record/tail or snapshot guarantees. |
| SAW-INT4 / BDR-INT4 | Experimental local CUDA cache and host/console path use BDR-16 and 136-byte records per 256-element head. `--rkva-range-storage saw_int4` requires negotiated native layout 6 and E5M2 activation transport; if negotiation fails, the explicit request fails instead of falling back to Q4. Verify the `native SAW-INT4 bulk descriptor=6` log. |
| TurboQuant NC | Experimental local CUDA K/V use different 130-byte K and 132-byte V records per 256-element head. `--rkva-range-storage turboquant_nc` requires native layout 8 and E5M2 activation transport, with K padded to 132 bytes per head on the wire; failed negotiation does not fall back to Q4. See the [NC experiment](docs/turboquant-nc-experiment.md) for constraints and evaluation. |
| OSCAR-INT2 | Parser names and Xbox codec/shader work exist, but the audited host range configuration does not wire up an OSCAR end-to-end route. Treat this as incomplete experimental code, not a working launch recipe. |

**Experimental local cache formats:** paired `--cache-type-k saw_int4 --cache-type-v saw_int4` now selects the real SAW-INT4 BDR-16 codec, and paired `turboquant_4bit_nc` selects the separate NC K/V formats. Both require supported CUDA KV offload, FlashAttention and 256-dimensional K/V heads; they are not supported as MTP draft contexts. NC additionally requires one non-unified sequence and no paged cache or speculative rollback. These selections do not by themselves enable an Xbox path. `oscar_int2` remains an alias of ordinary `q2_0` (internal `Q2_0S`), not a local OSCAR codec.

See the [preliminary four-bit KV evaluation](docs/4bit-kv-evaluation-20261104.md) for measured KLD, request timings and the limits of those comparisons.

**Performance controls.** Native bulk paths default to overlapping local attention with remote work; `GGML_RKVA_ASYNC_LOCAL_REMOTE=0` serializes them for comparison. Native KVarN bulk automatically negotiates FP8 when the peer advertises the RNE codec, otherwise F16. Explicit wire selection overrides that choice. SplitZip is deactivated and rejected.

`--rkva-range-kernel reference|optimized|balanced|fine|coarse` chooses a remote kernel policy (reference is the backend default). `--rkva-range-fuse auto|0|1` controls negotiated upload+attention fusion: automatic falls back to separate requests, while `1` requires support. `--rkva-prefill-query-chunk 8` groups eligible standard remote prefill queries without shrinking the CUDA batch; `0` disables it. `--rkva-tcp-prefetch` is experimental and off by default. Fewer RPCs or a faster kernel do not by themselves establish end-to-end throughput or output parity.

On Xbox, eligible native KVarN4 row-lane decode kernels are enabled unless LocalState contains `rkva-decode-rowlane-off.flag`. `rkva-mq-i8.flag` opts into approximate INT8 prefix-prefill kernels; unsupported shapes retain the existing path. These files are sampled at RKVA HELLO, not continuously. See the [optimization policy](docs/rkva-final-optimizations.md) for shape gates and the distinction between implementation, operator-reported results and reproducible benchmarks.

The CLI also exposes backend tuning switches for INI/preset use: `--cuda-graph-remote-min-stable-calls` (default 4), `--ovf-packed-view`, `--ovf-cont-kv`, `--ovf-tail-local-cuda`, `--ovf-qwht-cuda` (all four opt-in), and `--vk-get-rows-q4-0-f16vec` (enabled by default). These select graph/mask/layout, tail placement, Q-transform placement or Vulkan gather behavior; leave them at defaults unless measuring the matching path. Boolean switches have `--no-...` forms. See [argument definitions](common/arg.cpp), [position-split scheduling](docs/position-split-decode-scheduling.md), [RKVA critical-path analysis](docs/rkva-decode-critical-path.md), [TCP overflow protocol](docs/xbox-position-overflow.md) and [host implementation](ggml/src/ggml-remote-attn/ggml-remote-attn.cpp) for precise gates and compatibility.

### Verified Qwen3.5 deployment (2026-09-20)

The development checkout is `/home/hjotha/beellama.cpp` on GOKAYA; its branch is `main` and `origin` is `hjotha/beellama.cpp`. The verified Qwen3.5 instance runs from `/home/hjotha/beellama-vulkan-explain-build/bin/llama-server`, reporting `0.4.7-dev`, build `12275`, commit `712c8f9ea`. The user service is `qwen35-4b-mtp-8092.service`.

| Setting | Observed configuration |
| --- | --- |
| Model / public alias | `Qwen3.5-4B-MTP-Q4_K_M.gguf` / `qwen-3.5-4b-mtp-vulkan` |
| Backend / port | Radeon APU, `--device Vulkan0`, port `8092` |
| Context / slots | `--ctx-size 2048 --parallel 2`; HTTP slots report **1,024 tokens per slot** |
| Batch / ubatch / CPU threads | `256 / 256 / 8` |
| Target and draft KV | `q4_0 / q4_0`, FlashAttention enabled |
| Speculation | `draft-mtp`, draft maximum `2`, acceptance cutoff `0.80` |
| RAM prompt cache / checkpoints | `--cache-ram 0 --ctx-checkpoints 1` |
| AMD governor | `--gpu-power-backend amdgpu --apu-tdp 20` |
| Graphics/fabric clocks | Automatic; no clock or fabric-state flags in the active command |
| Adaptive resident switching / paged KV | Not enabled for this Vulkan instance |

Read-only verification returned `/health: {"status":"ok"}`, two slots with speculation enabled, and the model path above. This is a dated configuration snapshot, not a throughput benchmark or a new validation of every feature. The older Qwen3.8 CUDA/adaptive configuration under `/home/hjotha/llama` belongs to the imported fork's operational history; it is not this Qwen3.5 launch.

### Adaptive context with resident weights

Enable this mode with `--ctx-size-mtp N`; the default `0` preserves ordinary server behavior. `--ctx-size` sets the long capacity. `--mtp-max-tokens` sets the medium-profile budget threshold (defaults to `--ctx-size-mtp`). `--ctx-size-mtp-short` sets the short-profile context size, `--mtp-short-max-tokens` sets its budget threshold, and `--spec-draft-n-max-short` sets the draft N for the short profile (default: 4).

The following is the historical three-profile CUDA example, with local paths replaced by placeholders; size it for the selected model and available VRAM:

```sh
GGML_DISABLE_VULKAN=1 GGML_CUDA_GRAPH_RECOVERY_HEADROOM_MB=18 \
./build/bin/llama-server \
  --model /path/to/qwen35-family-mtp.gguf \
  --ctx-size 97536 --ctx-size-mtp 56320 --mtp-max-tokens 56320 \
  --ctx-size-mtp-short 32768 --mtp-short-max-tokens 32768 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-max-short 4 \
  --spec-draft-p-min 0.80 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 \
  --device CUDA0 --gpu-layers 99 --parallel 1 --fit off \
  --batch-size 256 --ubatch-size 256 --flash-attn on \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --cache-ram 2048 --ctx-checkpoints 1 --load-mode none \
  --slot-save-path /path/to/dedicated-slot-cache/ --slot-save-auto \
  --no-context-shift --metrics --host 127.0.0.1 --port 8090
```

Create the dedicated cache directory first and use a free port. GPU governors are optional and described below.

The source also supports optional fourth/fifth/sixth profiles, `xlong`, `xxlong`, and `xxxlong`, through `--ctx-size-xlong` / `--ctx-size-xxlong` / `--ctx-size-xxxlong` and `--xlong-max-tokens` / `--xxlong-max-tokens` / `--xxxlong-max-tokens`. Their context sizes and thresholds must follow the preceding tiers. Every tier independently enables MTP with a positive `--spec-draft-n-max-{s,m,l,xl,xxl,xxxl}` value or selects target-only operation with zero. The resident MTP draft KV cache can be selected per tier with `--spec-draft-type-k-s/-m/-l/-xl/-xxl/-xxxl` (and the `-v` counterparts), defaulting to the global `--spec-draft-type-k`/`--spec-draft-type-v` — e.g. a compact KVarN draft on XL while S/M/L keep q4_0. Each has independent batch/ubatch controls, such as `--batch-size-xlong` and `--ubatch-size-xlong`, to reduce workspace at larger contexts. Short aliases `--ctx-size-s`, `--ctx-size-m`, `--ctx-size-l`, `--ctx-size-xl`, `--ctx-size-xxl`, and `--ctx-size-xxxl` are available. All six tiers expose target K/V controls (`--cache-type-k-s/-m/-l/-xl/-xxl/-xxxl` and the `-v` counterparts), draft K/V controls and per-tier `--spec-draft-p-min-*` thresholds. Long-form aliases such as `--cache-type-k-xlong` remain available; representation changes remain subject to restore compatibility. These options do not establish a hardware-independent context ceiling.

**Selection and lifecycle (three-profile example above)**

- Selection counts the complete formatted prompt, including cached tokens, plus the normalized output reserve. With no finite request/server output limit, 4,096 tokens are reserved for selection only; this does not impose a new generation limit.
- If total budget <= 32,768 tokens, the server selects the short profile (`mtp-short`, N=4).
- If total budget is between 32,768 and 56,320 tokens, the server selects the medium profile (`mtp`, N=2).
- If total budget exceeds 56,320 tokens, the server selects the long profile (`long`, N=`--spec-draft-n-max-long`, or target-only when zero, up to 97,536 tokens).
- An explicit budget above the largest enabled capacity is rejected before switching.
- The server boots in the short profile (`mtp-short`) and switches between requests after active work is drained.
- Transitions preserve model weights in GPU memory. The MTP head weights are moved between VRAM and host RAM only when crossing between an MTP profile and a target-only profile.
- Transition failures attempt rollback to the previous profile. If rollback also fails, the server publishes `state=unavailable` and rejects inference with HTTP 503.

**RAM cache and explicit slot files across profiles**

The adaptive RAM prompt cache carries target state, draft/speculative state and checkpoints across profile switches:
- Layout and attention semantics: `common_prompt_cache_layout()` checks tensor layout semantics rather than buffer capacity, so cached prefixes remain compatible across profile transitions.
- Automatic cache preservation: when a profile switch occurs, `slot.prompt_save(*prompt_cache)` serializes valid prefixes and checkpoints into the global RAM cache (`--cache-ram`) before tearing down the old context. The new profile context rehydrates compatible prefixes via `slot.prompt_restore`, avoiding repeated prefill.
- Explicit slot persistence: `POST /slots/{id_slot}?action=save` and `?action=restore` record profile identifiers (`0` = medium MTP, `1` = long, `2` = short MTP). When restoring a snapshot from a different profile, the server automatically triggers a dynamic transition (`switch_adaptive_context(snapshot.profile)`), reloads MTP weights to GPU if needed, and applies the saved KV state.

`adaptive_context` in `/props`, `/models` and `/slots` exposes `enabled`, `profile`, `state`, `context_size`, `context_size_long` and `mtp_weights_resident`.

**Supported scope:** dense Qwen35-family MTP models, with one MTP head, one CUDA device, one slot, traditional KV and `fit=off`. CPU lifecycle checks are supported with `--gpu-layers 0`. Adaptive mode rejects external draft models, other speculative backends, paged KV, `--kv-unified-per-slot`, multimodal input, LoRA/control vectors and automatic sleep. These restrictions apply to adaptive mode, not to all upstream server features.

See the [server usage guide](tools/server/README.md), [lifecycle and selection code](common/common.cpp), [server transitions and slot persistence](tools/server/server-context.cpp), [RAM cache implementation](tools/server/server-task.cpp) and [model identity implementation](tools/server/server-model-identity.cpp).

### Automatic disk prompt cache

Opt-in `--slot-save-auto` saves evaluated prompt/target KV state in a dedicated `--slot-save-path`, allowing compatible prefixes to be reused across requests and process restarts.

| Option | Default | Meaning |
| --- | --- | --- |
| `--slot-save-auto` | Disabled | Enables automatic save/restore; requires a slot-save directory. |
| `--slot-save-block N` | 256 | Token-ID block size used for prefix indexing. |
| `--slot-save-max-count N` | 64 | Maximum retained snapshots; `0` removes this limit. |
| `--slot-save-max-mb N` | 32768 | Store budget in MiB; `0` removes this limit. Oversized publications are rejected. |

Environment equivalents are `LLAMA_ARG_SLOT_SAVE_AUTO`, `LLAMA_ARG_SLOT_SAVE_BLOCK`, `LLAMA_ARG_SLOT_SAVE_MAX_COUNT` and `LLAMA_ARG_SLOT_SAVE_MAX_MB`. Retention limits also apply to manual saves. `--cache-ram` controls the RAM prompt cache, not total process/system memory.

**Unified file format.** Automatic caching and the streaming upward router handoff share a canonical native target-state file with a bounded, checksummed manifest and optional embedded regeneration logits. New writes do **not** create separate `.meta` / `.logits` sidecars. Publication uses a private temporary file, sync and atomic rename; failed preflight/publication leaves a previously valid destination intact. Explicit adaptive slot files retain their separate format with profile, draft/carry and checkpoints.

**Identity and restore.** SHA-256 model identity covers actual GGUF shards and effective metadata overrides, with a file-stamp-keyed sidecar caching the model digest. Snapshot lookup checks tokens, model identity and effective attention/cache/RoPE layout; batch and capacity may differ when compatible. Payload validation uses the selected file's checksum. The streaming loader requires an empty destination, publishes state only after successful validation and clears it on a late failure. An 8 MiB transfer buffer bounds payload staging; metadata, token vectors, context storage and reservations still consume memory proportional to context.

**Recurrent and MTP semantics.** Saved prefixes contain evaluated tokens, so the last sampled token may need evaluation on continuation. FULL/recurrent state cannot rewind arbitrary prefixes. A managed MTP prompt branch point can save the N-1 target prefix, then restore it and decode a real suffix to rebuild draft/carry before speculation resumes. This special bootstrap is gated on managed weights; ordinary unmanaged MTP does not use that reconstruction path. Exact no-MTP prompt hits can use validated embedded logits without prompt evaluation. Missing/incompatible state or unavailable speculative reconstruction falls back to normal prefill.

**Store boundaries.** Use a dedicated directory with trusted local writers: retention owns the snapshots, and checksums detect corruption rather than authenticate writers. Requests disabling prompt caching, embeddings/reranking and media prompts are excluded from automatic reuse; adapters/control vectors disable automatic persistence when identity cannot safely cover them. Disk I/O can delay queued work. This is a best-effort cache, not a durable conversation archive or a guarantee of cache hits.

The implementation and current format are documented in [unified KV snapshots](tools/server/README-router-state-streaming.md), [server context](tools/server/server-context.cpp) and [model identity](tools/server/server-model-identity.cpp). Existing [slot tests](tools/server/tests/unit/test_slot_save.py), [streaming tests](tests/test-state-file-stream.cpp) and [restart harness](tools/server/tests/router_state_auto_restart.py) exercise restore/fallback behavior. Older records using separate sidecars describe earlier formats.

### Native overflow snapshots and recovery

Native Xbox overflow has a separate, **experimental and opt-in** persistence path. A supported FULL snapshot pairs host producer state with the Xbox snapshot manifest; a local Q4/Q8 bookkeeping file cannot recreate the original native records. Current native KVarN4 disk support is limited to one sequence, revision-3 geometry with 256-dimensional heads and 128-token groups, compatible exact-tail settings, and a peer advertising the native snapshot capability. Explicit slot save/restore requires a target-only context without an active speculative draft/carry state.

Native Q4/Q8/SAW/NC row paths do not have a corresponding FULL snapshot codec; they refuse to reconstruct native records from the bookkeeping companion. E4/v3 native snapshots are not advertised. Use a supported KVarN4 snapshot path or recompute the prompt rather than assuming those formats are interchangeable.

Bounded streaming restore supports a local, body-backed F16 precision-tail overlay with single-sequence source and destination, without SWA, transposed V or shared ownership. Other precision-tail layouts remain refused and may require the legacy restore API or recomputation. Explicit router transfers do not automatically fall back to the legacy reader.

| Switch | Purpose (all disabled by default) |
| --- | --- |
| `--rkva-disk-snapshots` | Enable the RKVA native snapshot accelerator after capability negotiation. |
| `--slot-save-split-prefix` | Publish a complete local-only checkpoint before the first native overflow append. |
| `--native-snapshot-auto-save` | Automatically capture resident native overflow snapshots. |
| `--native-snapshot-auto-restore` | Attempt automatic native overflow restore at startup. |
| `--adaptive-direct-pure-disk-restore` | Restore an eligible pure KVarN disk prefix directly after leaving the mixed XXXL profile. |

These switches also have `--no-...` forms and bridge to their backend environment gates. They do not bypass model/layout identity, memory admission, peer capability or producer-state checks. Pure local prefixes retain the ordinary snapshot format. Standard local-cache snapshot read/write is also present for position-split layouts; it does not make mixed or native formats interchangeable.

MTP over a position-split target separately requires `LLAMA_MTP_POSITION_SPLIT=1`, one non-unified sequence without SWA and sufficient VRAM for the draft/reservation checks. A step crossing `P` runs non-speculatively. This gate does not replace native peer rollback negotiation.

Native resident rollback is separate from durable snapshots: negotiated KVarN rewind support retains bounded original inputs, checks every layer's frontier and can repair at most 128 removed rows (draft depth capped at 127 plus the verification anchor). Uncertain transport acknowledgments invalidate the remote owner rather than continuing with unverified KV. Unsupported peers or layouts reject the operation or use the documented cache-miss/prefill fallback.

The native Xbox store is bounded to **8 objects / 8 GiB**, including incomplete staging directories. It does not evict published native pairs or clean staging automatically. Deleting a host cache file alone does not reclaim Xbox quota; a failed save can leave an orphan. These limits and recovery requirements differ from ordinary host-cache retention.

The repository also contains **managed snapshot lifecycle, receipt/journal, peer-identity and durable-store research**. The `RKVA_MANAGED_SNAPSHOT_PHASE2/3/4`, `RKVA_MANAGED_SNAPSHOT_ACTIVATION` and `RKVA_PEER_IDENTITY_STORE` build gates default to OFF. Activation composition is library/test code, is not wired to a production listener, and still requires independent authentication/durability/console qualification. Enabling these test gates does not create a production-safe durable store. The UWP durable-I/O skeleton and host tests are not proof of power-loss safety on an Xbox.

**Inspection and reference management:** `llama-native-refs audit --store PATH --json` reports the host reference journal; migration and retirement are separate operator actions. `retire` is a dry-run unless `--execute` is supplied; execution removes matching host files and records their retirement, but never contacts Xbox. Remote object deletion is a separate step in [native-retire.py](tools/xbox/scripts/native-retire.py). The read-only [native key inspector](tools/rkva-native-key-inspect/README.md) validates one explicitly qualified fixed Qwen35 snapshot profile on Linux/OpenSSL. The [native object inspector](tools/rkva-native-object-inspect/README.md) checks a local copy against a separately trusted expected manifest. These tools do not establish peer availability, model-output equivalence, safe garbage collection or durable storage.

Read [native overflow snapshots](docs/xbox-native-overflow-snapshots.md), [native rollback and descriptors](docs/xbox-native-kvarn4-experimental.md), [managed activation status](docs/rkva-managed-snapshot-activation.md), [peer identity](docs/rkva-peer-identity-store.md), and the [console qualification matrix](docs/rkva-snapshot-console-qualification-matrix.md) before relying on persistence. Keep an independent copy of any data that must survive failures.

### Context-based router mode

The earlier multi-process design remains available as an alternative to resident switching:

- Preset entries can share a `route-group` public name and use `route-max-tokens` thresholds. The router chooses the smallest fitting tier for prompt plus requested output, with a byte estimate on cold start until tokenization is available.
- Selection is recalculated for each request. Conversations can return to a smaller tier; the old README's claim that conversation pinning prevents demotion is obsolete.
- `--models-max 1` limits loaded children. Swaps wait for active work, and cold-load request reservations protect concurrently arriving requests.
- `X-Conversation-Id` associates upward state handoff between child processes. With a persistent store, canonical snapshots survive child/router shutdown and remain subject to the shared retention policy; route cleanup drops transient references/files. Reverse interchild migration is not implemented.
- A fixed no-MTP tier can stream a compatible target snapshot without materializing a second full payload in RAM. Invalid identity/layout/checksum/capacity falls back to prefill.
- An explicit compact tier can convert `q4_0/q4_0` target snapshots to KVarN through `llama_state_seq_convert_file` / `llama_state_seq_convert_data`. Conversion is CPU-side with bounded groups/workers, preserves hybrid recurrent/conv bytes, and records provenance in the persisted result. Converted snapshots can be reused after restart without converting again.
- Conversion accepts one stream and one contiguous sequence at positions `0..n-1`, with untransposed q4_0 K/V and matching row/layout metadata. It is **lossy** and is not equivalent to a native KVarN prefill; arbitrary cache-format conversion is not supported.
- Chat/Responses compatibility and both OpenAI/Codex model-list payloads remain available in router mode.

Router swaps unload/load child processes; adaptive mode instead rebuilds contexts inside one model process. See [snapshot/handoff/conversion contract](tools/server/README-router-state-streaming.md), [conversion tests](tests/test-state-convert-q4-kvarn.cpp), [router implementation](tools/server/server-models.cpp), [server options](tools/server/README.md) and the [historical router design and measurements](docs/mtp-router-split-plan.md).

### CUDA memory recovery and GPU governors

| Feature | Behavior and controls |
| --- | --- |
| CUDA Graph stability | Handles changing prompt shapes, graph capture/instantiation failure and stale graph cleanup. Recoverable pressure can fall back to ordinary kernels and re-enable graphs after memory recovers. |
| Preventive graph margin | `--cuda-graph-recovery-headroom-mb` / `GGML_CUDA_GRAPH_RECOVERY_HEADROOM_MB` controls the free-VRAM check; **source default: 18 MiB**. It does not reserve VRAM or make every OOM recoverable. |
| CUDA allocator recovery | Restores recoverable VMM-pool OOM handling and bounds retries/allocation behavior. |
| IQ1_M workspace and kernels | Bounds full-dequantization workspace via MMVQ, adds MMQ/tensor-core support and initializes only the selected MMQ variant. |
| KVarN prefill workspace | CUDA materialization windows are chunked according to free VRAM, avoiding an oversized temporary buffer during prompt processing. |
| Backend isolation | Presence of `GGML_DISABLE_VULKAN` disables Vulkan registration/initialization, even when its value is `0`. Omit it for Vulkan / hybrid remote-attn workloads. |

The phase-aware governor runs inside the server, deduplicates unchanged settings, and restores controls on supported idle/shutdown paths. Backend selection is explicit: **`nvml` for NVIDIA, `amdgpu` for Linux sysfs/Ryzen, and `dual` for concurrent multi-GPU governance (NVIDIA eGPU + AMD APU/iGPU).**

| Parameter | Environment variable | Meaning |
| --- | --- | --- |
| `--gpu-power-backend auto\|nvml\|amdgpu\|dual` | `LLAMA_ARG_GPU_POWER_BACKEND` | NVML for NVIDIA, `amdgpu` for AMD, or `dual` for concurrent NVIDIA NVML + AMD sysfs/Ryzen SMU governance. |
| `--gpu-power-device N` | `LLAMA_ARG_GPU_POWER_DEVICE` | NVML index, or primary GPU index; default `0`. Independent of inference `--device`. |
| `--gpu-power-amd-device N` | `LLAMA_ARG_GPU_POWER_AMD_DEVICE` | Dedicated AMD DRM card index for `dual` backend mode; default `0`. |
| `--gpu-power-prefill W` | `LLAMA_ARG_GPU_POWER_PREFILL` | NVIDIA power limit during prompt processing; requires the decode option. |
| `--gpu-power-decode W` | `LLAMA_ARG_GPU_POWER_DECODE` | NVIDIA power limit during generation; requires the prefill option. |
| `--gpu-mem-clock-prefill MHz` | `LLAMA_ARG_GPU_MEM_CLOCK_PREFILL` | NVIDIA **memory** clock during prompt processing (or legacy AMD SCLK in standalone `amdgpu` mode). |
| `--gpu-mem-clock-decode MHz` | `LLAMA_ARG_GPU_MEM_CLOCK_DECODE` | NVIDIA **memory** clock during generation (or legacy AMD SCLK in standalone `amdgpu` mode). |
| `--amd-sclk-prefill MHz` | `LLAMA_ARG_AMD_SCLK_PREFILL` | Dedicated AMDGPU **graphics SCLK** clock target during prompt processing. |
| `--amd-sclk-decode MHz` | `LLAMA_ARG_AMD_SCLK_DECODE` | Dedicated AMDGPU **graphics SCLK** clock target during generation. |
| `--gpu-fabric-state N` | `LLAMA_ARG_GPU_FABRIC_STATE` | AMD raw fabric DPM state index `0..31` during prefill/decode; omit to leave automatic. |
| `--apu-tdp W` | `LLAMA_ARG_APU_TDP` | Ryzen APU STAPM, fast and slow limits, each set to W while active; restores original values at idle. |

**Recurrent-state placement:** `--no-offload-rs` keeps the recurrent SSM state in host RAM while attention KV remains on the selected accelerator. This can release VRAM for local KVarN layers, but recurrent-state transfers may reduce decode speed; compare with and without the flag on the intended model and context. The default keeps recurrent state on the model device.

**Local Vulkan attention:** `--remote-attn vulkan:0 --remote-attn-layers 16`
keeps Qwen3.5/3.8 target weights, Q/K/V projections and recurrent state on the model
GPU and places the selected full-attention KV caches and attention operations on
Vulkan. It uses the native GGML scheduler and ordinary KV/KVarN memory managers,
including precision tails, speculative rollback and slot state. The attention
core normally runs on Vulkan during both prefill and decode. The opt-in
`--remote-attn-prefill migrate` path now supports CUDA prefill, asynchronous
KVarN mirroring and a decode handoff within the restrictions in
[split attention](#split-attention-and-xbox-rkva). TCP Xbox RKVA remains a
separate transport.

The earlier local transport implementation returned zeros instead of computing
attention. Its performance and quality claims are invalid; see the correction in
[the local-split plan](docs/beellama_local_split_iq3_xxs_plan.md). Start with a clean
slot-cache directory when upgrading from that implementation.

**Dual GPU Mode (`--gpu-power-backend dual`):** Concurrently manages NVIDIA discrete/eGPU (NVML power limits + memory clocks) and AMD APU/iGPU (Ryzen SMU TDP + sysfs graphics SCLK). Perfect for hybrid inference pipelines (e.g. CUDA0 compute + Vulkan:0 remote-attention offloading).

**NVIDIA:** power options must be positive and supplied together. Idle retains the last power limit; shutdown/sleep restore the original. Memory-clock options operate independently; idle and phases without a target release the applied lock/offset. GPU/driver permissions and supported ranges still apply.

**AMD graphics and fabric:** `--amd-sclk-prefill` / `--amd-sclk-decode` (or `--gpu-mem-clock-*` in standalone `amdgpu` mode) write SCLK through `pp_od_clk_voltage`. The backend checks OD ranges, commits writes and restores the saved SCLK range/performance level. `--gpu-fabric-state` writes `pp_dpm_fclk`, controlling coupled fabric/memory states.

**Ryzen APU TDP:** requires Linux, `libryzenadj.so`, Ryzen SMU access and `--gpu-power-backend amdgpu` or `--gpu-power-backend dual`. Programmed power limits are firmware settings, dynamically engaged during prefill/decode and restored to base power profiles at idle.

```sh
# Example Dual-GPU launch with concurrent NVIDIA + AMD power and clock governance:
# --gpu-power-backend dual \
# --gpu-power-device 0 --gpu-power-prefill 200 --gpu-power-decode 170 \
# --gpu-mem-clock-prefill 10501 --gpu-mem-clock-decode 10501 \
# --apu-tdp 20 --amd-sclk-prefill 2700 --amd-sclk-decode 2700
```

Programmed power limits are firmware settings, not a guarantee that instantaneous measured package power stays below the same number. A fixed clock is not a demonstrated speedup for every workload. Normal idle/shutdown restoration cannot run after an uncatchable kill or power loss.

See [GPU governor implementation](tools/server/server-gpu-power.cpp), [governor tests](tests/test-server-gpu-power.cpp), [server usage](tools/server/README.md), [CUDA allocator/graph handling](ggml/src/ggml-cuda/common.cuh), and the historical NVIDIA [power](docs/phase-aware-nvidia-gpu-power-governor.md) / [memory-clock](docs/phase-aware-nvidia-gpu-memory-clock-governor.md) design documents.

### Paged KV, SnapKV and other speculation

These optional paths remain in the fork; they are not enabled in the Qwen3.5 deployment above.

| Capability | Options / implementation |
| --- | --- |
| Shared physical KV pool | `--kv-paged` shares blocks across sequences/slots. `--kv-block-size`, `--n-gpu-blocks` and `--n-cpu-blocks` control block size and physical capacity. |
| Elastic growth and migration | `--kv-paged-dynamic`, `--n-gpu-blocks-initial` and `--n-gpu-blocks-growth` separate initial allocation from growth, with attention-layer migration across registered GPU backends and optional CPU spill. |
| Automatic pool fitting | `--kv-paged-prealloc-max` calibrates capacity after model load, accounting for model, compute, hybrid/recurrent and MTP requirements, and caps dynamic growth. |
| Request admission | `--kv-paged-admission-blocks` and `--kv-paged-watermark` gate physical demand instead of treating logical context size as unlimited memory. Over-budget requests are rejected cleanly. |
| Multi-device placement | `--paged-attn-cuda` pins full-attention layers to the first offload device while tensor splitting can place recurrent-only layers elsewhere. Paged paths include shared multi-sequence batches and meta-buffer handling. |
| SnapKV selective retention | `--snapkv OW`, `--snapkv-retention`, `--snapkv-recent`, `--snapkv-pinned` and `--snapkv-budget-blocks` score and retain selected old pages while protecting configured leading/trailing windows. Streaming, episodic, per-head and per-sequence scoring paths and eviction timing are present. |
| Paged backends | CUDA/CPU paths plus Vulkan quantized paged attention, parallel prefill and Vulkan 1.1 Android compatibility work. Backend support does not imply equal speed or stability on every device. |
| Traditional KV fitting | Model-specific, compute-aware context fitting accounts for hybrid/MTP state. Use `--fit off` when supplying explicitly calibrated contexts. |
| DFlash2 | Separate draft-model speculation path with `p_min` and stochastic verification support; requires a matching drafter and model/backend validation. Adaptive resident mode supports only `draft-mtp`. |

**Multi-device DFlash2:** `--spec-draft-local-split` uses explicit host feature exchange instead of sharing target tensors across devices. `--spec-draft-local-prefetch` additionally prepares a predicted next block during greedy verification and backs off when reuse is rare. Both default to disabled; prefetch implies local split. The local-split gate requires one sequence, matching target/draft embedding widths, a plain DFlash2 block of 2–64 tokens, and excludes DSpark. Choose the draft device with `--spec-draft-device` and use a compatible plain DFlash2 model.

**Remote DFlash research transport:** POSIX hosts can use `DFLASH_XBOX_RPC=IPV4:PORT` with a compatible external DFL2 v2 peer (default port 50053). The selector stays local while features/hidden states cross the connection; geometry is checked during the handshake. This requires a single plain DFlash2 sequence, compatible widths and a block size of 2–64, and cannot be combined with local split. `DFLASH_XBOX_PIPELINE=1` opts into an experimental greedy pipeline. This is a different protocol from RKVA; the standalone DFlash research app was not imported as a second application in the current Xbox tree. See [the DFL2 client protocol](common/dflash-remote.h) and [Xbox migration scope](tools/xbox/README.md) before using it.

**MTP plus an auxiliary drafter:** `--spec-draft-shadow-model FILE` loads a DFlash auxiliary beside `draft-mtp`. Device, offload, draft length and cutoff have `--spec-draft-shadow-device`, `--spec-draft-shadow-ngl`, `--spec-draft-shadow-n-max` and `--spec-draft-shadow-p-min` controls. Default operation is observation only. `GGML_DFLASH_SHADOW_ACTIVE=1` enables the experimental suffix-reuse pilot, restricted to text-only, one-slot Qwen3.5-family MTP with one owned head. The [recorded hybrid experiment](docs/mtp-dflash2-hybrid-plan.md) found the tested active pilot slower than MTP alone; this is an available experiment, not a recommended speedup.

**Speculation measurements:** `--spec-draft-sampling greedy|probabilistic` selects proposal sampling and verification behavior; `--spec-draft-backend-sampling` controls draft sampler offload. `--spec-synth-len` and `--spec-synth-rates` are benchmarking-only synthetic acceptance controls. Their throughput must not be presented as real model acceptance or quality. Record actual target passes, accepted tokens and elapsed generation time when comparing speculative modes.

SnapKV retention is lossy and experimental: reducing physical KV can change output quality. Paged KV is not automatically faster than traditional KV; older Vulkan iGPU experiments include slowdown and failure cases. Context, pool sizes and throughput need validation for the selected model, backend and workload.

Use the [paged example and controls](examples/paged/README.md), [SnapKV episode benchmark](tools/snapkv-episode-bench.py), [40K/MTP benchmark](tools/snapkv-40k-mtp-bench.py), [argument definitions](common/arg.cpp), [speculation implementation](common/speculative.cpp), [KV calibration findings](docs/kv-calibration-findings.md) and [Vulkan iGPU notes](docs/notes-paged-kv-vulkan-igpu.md).

### Validation and operational history

The [adaptive implementation plan and dated evidence](plans/001-adaptive-context-resident-weights.md) records CPU lifecycle/cache tests, sanitizer runs, real CUDA short/long/short transitions, maximum-context requests, repeated cycles, fault/rollback checks and subsequent production fixes. Recorded 20-pair CUDA runs kept one main-model instance/load through 40 completions; those serial results are workload-specific, not a general concurrency or latency guarantee.

Reproducible coverage lives in [adaptive HTTP tests](tools/server/tests/unit/test_adaptive_context.py), [state/lifecycle tests](tests/test-save-load-state.cpp), [prompt-cache tests](tests/test-server-prompt-cache.cpp), [model-identity tests](tests/test-server-model-identity.cpp) and the [Gauntlet harnesses](gauntlet). The plan still records open work on detailed physical profiling, quantitative comparison with the router, broader concurrency, additional sanitizer coverage, persistence and rollback/soak validation. Implemented features and a successful deployment do not close all those gates.

The [previous production capture](gauntlet/production/production-final-20260914.txt), [unit snapshot](gauntlet/production/llama-server-root.service.final), [router report](docs/mtp-router-split-plan.md), [calibration notes](docs/kv-calibration-findings.md) and [OOM trace](docs/oom-reproduction-trace.md) are dated evidence from earlier releases. Their release paths, context ceilings, clock settings and free-VRAM figures are not current deployment facts. Historical passing tests also do not prove every newly combined backend/model feature.

## KV Cache Quantization

K and V cache types are set independently with `--cache-type-k` and `--cache-type-v`. The research is covered in articles: [KVarN KV Cache: Implementation and Benchmarks](https://anbeeld.com/articles/kvarn-kv-cache-implementation-and-benchmarks), [KV Cache Precision Tail: Implementation and Benchmarks](https://anbeeld.com/articles/kv-cache-precision-tail-implementation-and-benchmarks), and [KV Cache Quantization Benchmarks: KVarN, Precision Tail](https://anbeeld.com/articles/kv-cache-quantization-benchmarks-kvarn-precision-tail).

### KV Cache Recommendation Ladder

The measurements come from Qwen 3.6 27B Q5_K_S at 64K context on Wikitext-2 raw with `-b 2048 -ub 512` on an RTX 3090. Median KLD is the primary quality metric; lower is better.

| K / V | Tail | Size | Size vs bf16 | Median KLD | 99.9% KLD | What it is for |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bf16 / bf16` | 0 | 4096 MiB | 100.0% | 0 | 0.000050 | Reference |
| `q8_0 / q8_0` | 1024 | 2272 MiB | 55.5% | 0.000897 | 0.087699 | Standard fidelity with a precision tail |
| `kvarn8 / kvarn8` | 1024 | 2256 MiB | 55.1% | 0.000871 | 0.087639 | Best measured quality below BF16 |
| `q8_0 / q8_0` | 0 | 2176 MiB | 53.1% | 0.000909 | 0.093029 | Standard fidelity |
| `q8_0 / q6_0` | 1024 | 2016 MiB | 49.2% | 0.000894 | 0.091098 | q8_0 quality within noise, 256 MiB less |
| `kvarn6 / kvarn6` | 1024 | 1744 MiB | 42.6% | 0.000879 | 0.084629 | High-end value pick |
| `kvarn6 / kvarn5` | 1024 | 1616 MiB | 39.5% | 0.000886 | 0.092778 | Much cheaper, almost as good |
| `kvarn5 / kvarn5` | 1024 | 1488 MiB | 36.3% | 0.000897 | 0.087666 | Highest value in the mid-range |
| `q5_0 / q4_1` | 1024 | 1440 MiB | 35.2% | 0.000966 | 0.089128 | Standard option when VRAM-constrained |
| `kvarn5 / kvarn4` | 1024 | 1360 MiB | 33.2% | 0.000936 | 0.089469 | Balanced default |
| `q4_0 / q4_0` | 1024 | 1248 MiB | 30.5% | 0.001057 | 0.104486 | Compact standard cache |
| `kvarn4 / kvarn4` | 1024 | 1232 MiB | 30.1% | 0.000994 | 0.090391 | Cleaner than q4_0 for less memory |
| `kvarn4 / kvarn3` | 1024 | 1104 MiB | 27.0% | 0.001112 | 0.113968 | Smallest recommended tier |
| `kvarn3 / kvarn3` | 1024 | 976 MiB | 23.8% | 0.001316 | 0.139558 | When the context must fit |
| `kvarn3 / kvarn2` | 1024 | 848 MiB | 20.7% | 0.002424 | 0.238780 | Emergency compression |
| `kvarn2 / kvarn2` | 1024 | 720 MiB | 17.6% | 0.003811 | 0.450496 | Last resort |

A 1024-token tail is a useful starting point for low-bit Qwen caches. Prefer more body precision when old and recent tokens matter equally; consider 2048 only when the newest two thousand tokens are genuinely the privileged working set. Standard caches generally have slightly faster prefill.

Gemma 4 needs a separate decision. Its 1024-token sliding window makes a 1024 tail exact across most layers, sharply changing memory and throughput. Standard `q8_0 / q8_0` without a tail is the safer Gemma default when throughput and older-context coverage matter, and the benchmark results recommend avoiding quantized KV cache when Gemma quality is non-negotiable.

### Standard-Only KV Cache Ladder

Use this generic fallback ladder when KVarN or precision tails are unavailable. It is based on the same Qwen 3.6 27B benchmark, with every standard cache row using tail 0.

| K / V | Size | Size vs bf16 | Median KLD | 99.9% KLD | What it is for |
| --- | ---: | ---: | ---: | ---: | --- |
| `bf16 / bf16` | 4096 MiB | 100.0% | 0 | 0.000050 | Reference |
| `q8_0 / q8_0` | 2176 MiB | 53.1% | 0.000909 | 0.093029 | Compression with minimal losses |
| `q8_0 / q6_0` | 1920 MiB | 46.9% | 0.000937 | 0.093575 | 256 MiB below q8_0 |
| `q6_0 / q6_0` | 1664 MiB | 40.6% | 0.000960 | 0.091134 | High-end value pick |
| `q6_0 / q5_0` | 1536 MiB | 37.5% | 0.001054 | 0.094670 | Balanced default |
| `q5_0 / q5_0` | 1408 MiB | 34.4% | 0.001154 | 0.097070 | Last tier before the cliff |
| `q5_0 / q4_1` | 1344 MiB | 32.8% | 0.001433 | 0.122096 | Default when VRAM-constrained |
| `q5_0 / q4_0` | 1280 MiB | 31.3% | 0.001516 | 0.121068 | 64 MiB cheaper, worse median |
| `q4_0 / q4_0` | 1152 MiB | 28.1% | 0.001846 | 0.154408 | Smallest recommended tier |
| `q4_0 / q3_0` | 1024 MiB | 25.0% | 0.003313 | 0.218912 | When the context must fit |
| `q3_0 / q3_0` | 896 MiB | 21.9% | 0.004696 | 0.304186 | Emergency compression |
| `q2_0 / q2_0` | 640 MiB | 15.6% | 0.019374 | 1.198902 | Last resort |

### KV Cache Type Reference

<details>
<summary><strong>Quantized standard and KVarN cache types</strong></summary>

| Type | Origin | bpv | Size vs bf16 |
| --- | --- | ---: | ---: |
| `q8_0` | upstream | 8.5 | 53.1% |
| `kvarn8` | Huawei / fork | 8.375 | 52.3% |
| `q6_1` | fork | 7.0 | 43.8% |
| `q6_0` | fork | 6.5 | 40.6% |
| `kvarn6` | Huawei / fork | 6.375 | 39.8% |
| `q5_1` | upstream | 6.0 | 37.5% |
| `q5_0` | upstream | 5.5 | 34.4% |
| `kvarn5` | Huawei / fork | 5.375 | 33.6% |
| `q4_1` | upstream | 5.0 | 31.3% |
| `q4_0` | upstream | 4.5 | 28.1% |
| `iq4_nl` | upstream | 4.5 | 28.1% |
| `kvarn4` | Huawei / fork | 4.375 | 27.3% |
| `q3_1` | fork | 4.0 | 25.0% |
| `q3_0` | fork | 3.5 | 21.9% |
| `kvarn3` | Huawei / fork | 3.375 | 21.1% |
| `q2_1` | fork | 3.0 | 18.8% |
| `q2_0` | fork | 2.5 | 15.6% |
| `kvarn2` | Huawei / fork | 2.375 | 14.8% |

Unquantized `f32`, `f16` and `bf16` are also accepted. Backend kernel availability still limits usable pairs. The experimental local SAW-INT4 and TurboQuant NC formats, the OSCAR alias and native remote layouts are described in [split attention](#split-attention-and-xbox-rkva); they are not included in this standard/KVarN table.

Standard ratios come directly from each block format. KVarN ratios describe the compressed record body, including scale and zero-point metadata; the permanent exact sink, exact suffix, staging, and alignment add overhead.

</details>

## Installation

### Build this fork's development branch

```sh
git clone --branch main https://github.com/hjotha/beellama.cpp.git
cd beellama.cpp
```

Then select a build below. Local CUDA/Vulkan split attention needs both backends in the same build (`-DGGML_CUDA=ON -DGGML_VULKAN=ON`); TCP RKVA client sources are included in the core. Build/install the compatible Xbox application separately using the [Xbox guide](tools/xbox/README.md). Do not assume the upstream generic RPC server implements RKVA's attention protocol.

### Prebuilt

The following binaries and containers are distributed by **Anbeeld's BeeLlama**, on its [releases page](https://github.com/Anbeeld/beellama.cpp/releases). They must not be assumed to contain this fork's additional commits. Build this checkout from source to use the combined feature set.

| Platform | Backend | Asset suffix |
| --- | --- | --- |
| macOS arm64 | Metal | `bin-macos-arm64.tar.gz` |
| Ubuntu x64 | CPU | `bin-ubuntu-x64.tar.gz` |
| Ubuntu arm64 | CPU | `bin-ubuntu-arm64.tar.gz` |
| Ubuntu x64 | CUDA 12.4 | `bin-ubuntu-cuda-12.4-x64.tar.gz` |
| Ubuntu x64 | CUDA 13.1 | `bin-ubuntu-cuda-13.1-x64.tar.gz` |
| Ubuntu x64 | Vulkan | `bin-ubuntu-vulkan-x64.tar.gz` |
| Ubuntu x64 | ROCm 7.2 | `bin-ubuntu-rocm-7.2-x64.tar.gz` |
| Ubuntu x64 | SYCL | `bin-ubuntu-sycl-x64.tar.gz` |
| Windows x64 | CPU | `bin-win-cpu-x64.zip` |
| Windows x64 | Vulkan | `bin-win-vulkan-x64.zip` |
| Windows x64 | SYCL | `bin-win-sycl-x64.zip` |
| Windows x64 | CUDA 12.4 | `bin-win-cuda-12.4-x64.zip` |
| Windows x64 | CUDA 13.1 | `bin-win-cuda-13.1-x64.zip` |
| Windows x64 | HIP/Radeon | `bin-win-hip-radeon-x64.zip` |

Windows CUDA archives contain a `ggml-cuda.dll` backend; download the matching `beellama-<version>-cudart-win-cuda-*-x64.zip` runtime archive and extract it into the same folder. Windows SYCL and HIP archives ship as standalone packages with all required runtime DLLs bundled.

Anbeeld's Docker images are published to `ghcr.io/anbeeld/beellama.cpp`:

| Image | Acceleration | Platforms |
| --- | --- | --- |
| `server`, `server-cpu` | CPU | linux/amd64, linux/arm64 |
| `server-cuda`, `server-cuda12` | CUDA 12.4 | linux/amd64 |
| `server-cuda13` | CUDA 13.1 | linux/amd64 |
| `server-rocm` | ROCm | linux/amd64 |
| `server-vulkan` | Vulkan | linux/amd64 |
| `server-sycl` | SYCL | linux/amd64 |

Building from source with `-DGGML_NATIVE=ON` *may* result in a *tiny* bit better performance, so it might still be a good idea to do that if/when you decide to use this fork long-term.

### CUDA Build

```bash
# Linux (GCC + CUDA)
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON \
  -DGGML_CUDA_FA=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Windows (MSVC + CUDA)
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON ^
  -DGGML_CUDA_FA=ON ^
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel

# macOS (Metal)
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The default CUDA FlashAttention build covers 50 standard cache pairs and 15 KVarN fast-decode pairs, including the homogeneous F16 and BF16 pairs needed by precision tails. Add `-DGGML_CUDA_FA_ALL_QUANTS=ON` to compile all 169 standard and 36 KVarN pairs, or `-DGGML_CUDA_KVARN=OFF` to build without KVarN kernels.

### Vulkan Build

```bash
cmake -S . -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --parallel 2
```

Use a Vulkan SDK/development environment as described in the build guide. Shader compilation can consume substantial RAM; limit parallel jobs on shared-memory APUs. This builds the source without changing any running service.

### Other Backends

Bee inherits llama.cpp backend support, including Metal, HIP, Vulkan, SYCL, BLAS, CANN, MUSA, OpenVINO, OpenCL, and RPC. Use the upstream-style build docs in [docs/build.md](docs/build.md) and backend-specific pages under [docs/backend](docs/backend).

## Common Commands

### Local CLI

```sh
llama-cli -m model.gguf
llama-cli -m model.gguf -cnv --chat-template chatml
llama-cli -m model.gguf -n 256 --grammar-file grammars/json.gbnf -p "Request: schedule a call at 8pm; Command:"
```

### OpenAI-Compatible Server

```sh
llama-server -m model.gguf --port 8080
llama-server -m model.gguf -c 16384 -np 4
llama-server -m model.gguf -md draft.gguf
```

### DFlash Speculative Decoding

```sh
llama-server -m target.gguf --spec-type draft-dflash \
  --spec-draft-model drafter.gguf \
  --spec-draft-ngl all \
  --spec-dm-controller profit \
  --flash-attn on --cache-type-k q5_0 --cache-type-v q4_1
```

DFlash1, DFlash2, and non-MLA DSpark can use an owned draft KVarN cache with
`--spec-draft-type-k/v kvarnN`. On capable CUDA devices, supported DFlash1/DFlash2
non-causal block attention consumes compressed KVarN records directly; unsupported
shapes and backends materialize the body. Multi-stream SWA draft caches retain
the materialized route; non-MLA DSpark stays materialized.

### KVarN Target Cache

```sh
# Balanced general starting point from the benchmark ladder
llama-server -m model.gguf --flash-attn on \
  --cache-type-k kvarn5 --cache-type-v kvarn4 \
  --kv-tail-tokens 1024
```

### KVarN MTP Draft Cache

Qwen3.5/Qwen3.6 dense and MoE MTP, and standalone Qwen3.8/Qwen4Exp MTP
sidecars, can select an independent draft-owned KVarN cache:

```sh
llama-server -m target.gguf --spec-type draft-mtp \
  --spec-draft-model mtp.gguf \
  --spec-draft-type-k kvarn4 --spec-draft-type-v kvarn2
```

The target and draft cache types are independent. A one-sided draft KVarN
selection promotes the other side to the same width with a warning. There is no
draft precision-tail option: the explicit draft tail request stays zero and
KVarN retains its intrinsic exact suffix of up to 128 tokens. Gemma 4 MTP shares
the target cache, so configure target `--cache-type-k/v kvarn*` instead of a
draft cache type. CUDA-qualified draft-simple, EAGLE3, DFlash1/2 and non-MLA DSpark can also use
independent draft KVarN. Unsupported MTP/MLA layouts and modes without an owned
KV context reject it; see the qualifications above.

### Router Mode With Presets

```sh
llama-server --models-dir /path/to/models
llama-server --models-preset presets.ini
```

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

- [BeeLlama features and public repo diff](docs/beellama-features.md)
- [BeeLlama args reference](docs/beellama-args.md)
- [Build docs](docs/build.md)
- [BeeLlama release process](docs/release.md)
- [Server docs](tools/server/README.md)
- [Docker docs](docs/docker.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework build script](build-xcframework.sh)
- [Completions](tools/completion/README.md)
- [Model implementations](src/models)
- [Release process](docs/release.md)

## Contributing

Keep PRs small and scoped. Run the narrowest relevant tests or benchmarks before opening a PR, and include the exact commands. For fork-specific changes, update the corresponding docs when behavior or args change.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for inherited llama.cpp contribution conventions and this fork's AI usage policy.

## Dependencies

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - HTTP client/server library used by `llama-server` - MIT
- [stb-image](https://github.com/nothings/stb) - single-header image decoder used by multimodal code - public domain
- [nlohmann/json](https://github.com/nlohmann/json) - single-header JSON library - MIT
- [miniaudio.h](https://github.com/mackron/miniaudio) - single-header audio decoder - public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - process launching helper - public domain
- [Intel OpenVINO](https://github.com/openvinotoolkit/openvino) - frontend header used in OpenVINO backend (`ggml/src/ggml-openvino/openvino/frontend.h`) - Apache-2.0
- Intel SYCL/oneAPI - SYCL backend (`ggml/src/ggml-sycl/`) - Apache-2.0 WITH LLVM-exception

See the `licenses/` directory for full license texts.

[![Support my work!](https://anbeeld.com/images/support.jpg)](https://anbeeld.com/support)
