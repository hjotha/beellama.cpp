# BeeLlama v0.5.0 argument reference

This page covers Bee-owned arguments and the upstream arguments whose behavior
BeeLlama extends. Run `llama-server --help` or `llama-cli --help` for the full
upstream surface. See [BeeLlama features](beellama-features.md) for use cases,
limits, and measurement guidance.

## SINQ-derived native IQ/Q preconditioning

See the [SINQ feature guide](sinq.md#quantizer-arguments) for all SINQ quantizer
arguments, defaults, JSON schemas and offline optimizer controls. Conditioned
GGUFs require BeeLlama at inference.

## KVarN cache types and SWA overrides

Prefill and decode can use different floating-point reduction paths. Reusing a
cache or snapshot therefore does not guarantee bit-identical logits or generated
tokens compared with recomputing the same prefix cold. The local CUDA Qwen3.5
KVarN alignment covers only selected prefill partitions; it does not remove
this variation for previously generated tokens or for remote attention.

### Experimental placement by occupied position

`llama-server --kv-position-split-p P` (INI `kv-position-split-p`, environment
`LLAMA_ARG_KV_POSITION_SPLIT_P`) fixes the local CUDA KVarN range to `[0,P)`
and the Vulkan Q4 overflow range to `[P,C)`. It is disabled by default. P must
be a positive multiple of 256 smaller than the effective context capacity C.
Use a single sequence, full attention, no context shift, no MTP, and native
`--remote-attn vulkan:DEV --remote-attn-layers full` with the supported Q4
overflow cache types. Unsupported configurations fail during initialization.

`LLAMA_OVF_QWHT_CUDA=1` opts the overflow path into pinning the F32 Q
Walsh-Hadamard transform (and its contiguous-view input) on the local CUDA
backend instead of the Vulkan overflow backend, removing one pre-local Vulkan
cluster per full-attention layer in both the grouped single-query decode and
the prefill (non-grouped) path. Only the exact value `1` enables it; unset,
`0`, or any other value keeps the existing placement byte for byte. At head
width 256 the CUDA transform is not bit-identical to the Vulkan one, so the
opt-in arm is validated by tolerance (nrmse, in
`test-position-split-merge-graph`), never by bitwise equality, and it is not a
default.

Adaptive profiles below `--remote-attn-min-context` clear this option with
their remote route; draft contexts also clear it. A snapshot with another P
does not authorize an implicit repartition. This option remains under the
acceptance protocol in [the occupancy plan](occupancy-placement-plan-20261002.md);
its availability alone does not mean production qualification has passed.

With `--kv-position-split-p P` and a TCP `--remote-attn HOST:PORT`, the RKVA
range protocol keeps positions `[0,P)` on CUDA and computes only `[P,C)` on
the remote server. It requires an RKVA v2 range server and one causal Qwen35
sequence. The remote companion must match its storage format: native KVarN4,
SAW-INT4 or TurboQuant NC, or matching Q4_0, Q8_0 or F16 rows. F32 transport
is accepted by the host for diagnostics, but the current Xbox standard-range
receiver does not accept it. No attention or KV upload RPC
runs below P; initialization may negotiate a connection for an active split
profile. `--remote-attn-min-context` still gates the configured adaptive
profile capacity, rather than individual positions. See
[Xbox positional overflow](xbox-position-overflow.md) for storage and state
semantics, including background preparation of overflow K/V while an eligible
local profile remains active.

The native-companion context adds fields to `llama_context_params`. Rebuild
applications and shared libraries together; a client built against the previous
by-value structure cannot safely load the new shared library.

`GGML_CUDA_GRAPH_REMOTE_MIN_STABLE_CALLS=N` optionally sets the minimum number
of stable calls before CUDA graph capture on each directly owned CUDA backend
of a TCP position-split context. `N` must be a positive decimal integer. The
setting is fixed before graph submission and applies to all phases of that
context, not just prefill. Local contexts and non-TCP routes ignore it. If the
option is absent, the existing `GGML_CUDA_GRAPH_MIN_STABLE_CALLS` setting and
its default of 4 remain in effect. For an opted-in TCP split, an invalid value,
missing CUDA backend, backend without the setter, or any composite meta
backend fails context creation. This includes a mix of CUDA and meta backends;
the policy does not configure nested backends. The option does not change the
CUDA graph memory guard. Hardware qualification is required before replacing an
existing production setting.

With thresholded local Vulkan remote attention, the server applies
`--amd-sclk-prefill`, `--amd-sclk-decode`, and `--gpu-fabric-state` only when
the active profile's configured capacity reaches `--remote-attn-min-context`.
Profiles below the threshold retain the original AMD clock policy. This gate
does not suspend `--apu-tdp` or NVIDIA power and memory-clock controls. Without
a local Vulkan threshold, the AMD clock options keep their ordinary phase-based
behavior. The APU TDP controller restores its initial limits on idle, so the
host's initial sustained, fast, and slow limits must already satisfy the desired
power ceiling.

KVarN values are `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, and
`kvarn8`. K and V may use different bit widths. Logical 64-dimensional K/V heads are
supported on the qualified CPU and CUDA routes with rectangular 64 x 128 K and
128 x 64 V records. D128/D256/D512 retain their existing 128 x 128 record ABI.

CUDA, ROCm/HIP, Vulkan, and CPU consume compressed KVarN records directly in
native FlashAttention paths. Vulkan requires shader Int64 and
buffer-device-address support for its direct route. An explicitly supported
materialization fallback retains compressed persistent storage when a native
route is unavailable. Pre-Turing NVIDIA GPUs use CUDA's portable rotated-domain
body-plus-tail route and require a CUDA 12.4 build or release package. CUDA
13.1 packages target Turing and newer architectures.

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `-ctk TYPE`, `--cache-type-k TYPE` | `LLAMA_ARG_CACHE_TYPE_K` | `f16` | Selects the target K cache. Bee adds the six KVarN values and standard `q6_0`, `q6_1`, `q3_0`, `q3_1`, `q2_0`, and `q2_1`. If only K or V is KVarN, the other side is promoted to the same KVarN width with a warning. |
| `-ctv TYPE`, `--cache-type-v TYPE` | `LLAMA_ARG_CACHE_TYPE_V` | `f16` | Selects the target V cache with the same values and one-sided promotion rule as `--cache-type-k`. |
| `-ctkd TYPE`, `--spec-draft-type-k TYPE` | `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K` | `f16` | Selects the draft K cache. Bee accepts the six KVarN values for draft-owned Qwen3.5/Qwen3.6 dense or MoE MTP and Qwen3.8/Qwen4Exp MTP. A one-sided KVarN selection promotes draft V to the same width with a warning. |
| `-ctvd TYPE`, `--spec-draft-type-v TYPE` | `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V` | `f16` | Selects the draft V cache with the same values and one-sided promotion rule. Target and draft cache selections remain independent. |
| `--kvarn-window-chunk N` | `LLAMA_ARG_KVARN_WINDOW_CHUNK` | `GGML_KVARN_WINDOW_CHUNK` or `65536` | Sets the target context's CUDA KVarN prefill materialization window. |
| `--spec-draft-kvarn-window-chunk N` | `LLAMA_ARG_SPEC_DRAFT_KVARN_WINDOW_CHUNK` | `2048` | Sets an owned draft context's CUDA KVarN prefill materialization window independently. |
| `--cache-type-k-swa TYPE` | `LLAMA_ARG_CACHE_TYPE_K_SWA` | Same as `--cache-type-k` | Overrides KVarN K precision for SWA layers. Accepts only the six `kvarnN` values, requires target KVarN, and must be paired with the V override. |
| `--cache-type-v-swa TYPE` | `LLAMA_ARG_CACHE_TYPE_V_SWA` | Same as `--cache-type-v` | Overrides KVarN V precision for SWA layers. Accepts only the six `kvarnN` values, requires target KVarN, and must be paired with the K override. |

Draft KVarN is runtime-qualified on CUDA for draft-simple, EAGLE3, the owned
MTP allowlist, DFlash1/DFlash2, and non-MLA DSpark. The CPU reference route is qualified
for owned MTP. Owned DFlash1/DFlash2 non-causal KVarN blocks use direct records
on capable CUDA devices for supported D128/D256/D512 shapes; unsupported
shapes and non-CUDA backends materialize without changing persistent storage.
Multi-stream SWA draft caches also retain materialized attention. Non-MLA
DSpark remains on the materialized route.
DSV4/MLA DSpark is incompatible with KVarN's dense K/V representation and fails
closed. Shared Gemma 4 MTP and MTP architectures outside the allowlist fail closed. For
Gemma 4 MTP, select target KVarN with `--cache-type-k/v`; the assistant reads
that shared persistent cache. HIP/ROCm and Vulkan DFlash-family draft KVarN
remain unqualified until backend runtime tests pass. N-gram modes do not own a
KV context and reject explicit KVarN `--spec-draft-type-k/v` selections during
argument validation.

Adaptive S/M/L/XL/XXL/XXXL profiles expose the same batch and cache override shape:
`--batch-size-{s,m,l,xl,xxl,xxxl}`, `--ubatch-size-{s,m,l,xl,xxl,xxxl}`,
`--cache-type-k/v-{s,m,l,xl,xxl,xxxl}`, and
`--spec-draft-type-k/v-{s,m,l,xl,xxl,xxxl}`. Omitted overrides inherit the shared
target or draft setting. Each tier's draft cache selection is active when its
corresponding `--spec-draft-n-max-{s,m,l,xl,xxl,xxxl}` value is positive and inactive
when it is zero.

CUDA KVarN prefill uses direct records on supported shapes and transient F16
K/V materialization windows on unsupported shapes.
D64 uses this tiled route when a query batch exceeds the backend's native
rotated-query limit. Decode remains record-native at every KV length.
`--kvarn-window-chunk N` and `--spec-draft-kvarn-window-chunk N` independently
set the positive token count per window for the target and owned draft contexts.
The draft option is useful for shallow speculative models whose transient F16
materialization workspace can otherwise outweigh their persistent KVarN cache
saving. The draft context defaults to `2048`; the target context falls back to
`GGML_KVARN_WINDOW_CHUNK`, which defaults to `65536`. Missing, zero, and
negative environment values use that target default. Values above the active KV
length are capped to that length. A smaller value reduces peak transient scratch
but adds partial-softmax merges and changes floating-point reduction order. It
does not alter context or persistent KV-cache capacity.

On causal Qwen3.5-family target contexts, use `--kv-paged --kv-block-size 128
--cache-type-k kvarn4 --cache-type-v kvarn4 --no-kv-unified` for a shared paged
pool on CPU or CUDA. Use equal batch and micro-batch sizes and one bookkeeping
CPU block. Each completed page beyond the first becomes one native KVarN4
record group. The first page and recent writable pages use FP16 staging.
`--kv-paged-prealloc-max` sizes the pool using KVarN record bytes. SnapKV, host
page swapping, layer migration, remote attention and exact KV tails are
unsupported with this layout.

On HIP/ROCm, KVarN prompt prefill defaults to the F32-accumulator WMMA route
on arches whose tiles accumulate in fp32 (RDNA3/gfx11); RDNA4 stays on the
portable route until its fp32 tiles qualify. `GGML_KVARN_AMD_PROMPT_PORTABLE`
opts a prompt back into portable-native direct-record attention: any nonzero
value (conventionally `1`) selects portable, while unset, `0`, or
non-numeric values keep the WMMA default. The check runs before the generic
probe, so opting in does not pay for a discarded WMMA pass.

## KV cache precision tail for quantized caches

The KV cache precision tail (KVCPT) makes the newest attention-visible entries exact in F16 or BF16 for
standard quantized and KVarN target caches. A partial tail keeps the complete
quantized body and adds a compact exact-history ring. The active ubatch remains
a separate graph-local exact source. A full-window SWA request uses a compact
native-exact ring and omits the unread compressed SWA body. Supported draft-owned
MTP KVarN caches do not inherit the target tail or expose a draft-tail argument:
their explicit request remains zero, while KVarN supplies an intrinsic exact
suffix of up to 128 tokens. Other draft and auxiliary contexts remain on
standard cache types.

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--kv-tail-tokens SPEC` | `LLAMA_ARG_KV_TAIL_TOKENS` | `0` | For standard caches, `0` keeps the ordinary cache path. For KVarN, omitted or `0` retains the intrinsic 128-token exact suffix; `none` explicitly disables the overlay. A positive number applies exactly to every canonical group, without rounding. `N0,N1` follows canonical group order, while `full=N,swa=N` accepts unique role aliases or structural IDs such as `full@l0`. Invalid, duplicate, incomplete, ambiguous, or wrong-length specifications fail context creation. `auto` requests 1024 exact tokens per applicable target-cache group, capped by that group's effective context or attention window. |
| `--kv-tail-type TYPE` | `LLAMA_ARG_KV_TAIL_TYPE` | `bf16` for standard caches; `f16` for KVarN | Selects `f16` or `bf16` exact storage for compact history and compact-native SWA. An explicit value overrides the cache-family default in either direction. Other types are rejected. |

An omitted tail type remains automatic until context placement. If the standard
BF16 default lacks a complete Metal or SYCL route but F16 is complete, automatic
selection warns and resolves once to F16. Explicit `--kv-tail-type bf16` fails
instead of changing the requested representation.

Explicit values are capped by the group's effective attention window and context
capacity. KVarN allocates whole physical groups without rounding the requested logical tail. Startup logs
show raw, requested, effective, and window lengths, the structural group ID,
participating layers, selected compact-overlay or compact-native-exact
representation, actual body and exact types, logical history rows, rollback
rows, graph-local body execution rows, owner backend, current-segment
presence, transient estimate, and memory increments. Native routes are checked
again against the final constructed operation. A mismatch fails context/graph
construction instead of allowing the scheduler to move that layer silently.

The CLI is parsed once into an immutable, model-independent request. Fit probes
and the final context bind that same request to the model's canonical cache
groups, so `auto`, positional, named, and KVarN-minimum policies cannot diverge
between estimation and allocation. Public callers that need the same behavior
can create a request with `llama_kv_tail_request_init`, keep it alive through
context creation, assign the borrowed pointer to
`llama_context_params::kv_tail_request`, and then free it with
`llama_kv_tail_request_free`.

Let `N` be the resolved exact length, `U` the physical ubatch limit, `R` the
advertised suffix-rollback horizon, and `S` the number of exact streams. Compact
persistent exact capacity is `(N + R) * S` rows and is independent of `U`.
`U` sizes only graph inputs and reusable transient workspace. Backend buffer
alignment may round bytes but does not add logical rows. Exact history remains
per logical sequence even with `--kv-unified`. Positive tails on K-only MLA or
DSA attention are rejected during context creation.

`R` comes from the context's rollback requirement. Contexts that otherwise
request no rollback retain one row for the common one-token capability probe;
it never defaults to `U`. The memory capability API reports this bound, and a
larger speculative removal must use the checkpoint/reprocess path before cache
metadata is mutated.

Partial exact overlays are compatible with `--split-mode layer` and
`--split-mode tensor`. Layer mode keeps each shadow with its ordinary K/V body.
Tensor mode shards standard body/shadow rows, KVarN records and staging, and
exact history at complete KV-head boundaries through the model's meta split
descriptor. Invalid or unsupported component splits fail during cache
construction rather than after graph execution starts.

KVarN's physical staging depth is independent of this logical policy. Increasing
`-ub` may increase transient work but never increases persistent exact coverage.
Completed 128-token records are committed eagerly for partial tails, while the
canonical exact history stores only `N + R` rows. A fully covered SWA group uses
`--kv-tail-type` for its `W + R` compact-native ring and allocates no SWA KVarN
records or stage; non-SWA and partially covered groups remain KVarN.

Partial SWA tails retain the upstream-aligned compressed `W + U` body because
older visible rows still use it. Full-window compact-native SWA has no body and
stores exactly `W + R` persistent rows. In both cases current K/V is consumed
directly by the same attention softmax before an explicitly ordered history
commit.

`llama-bench --kv-memory` reports cache-owned bytes directly. The
`kv_k_payload_bytes`, `kv_v_payload_bytes`, `kv_exact_history_bytes`,
`kv_rollback_reserve_bytes`, `kv_staging_bytes`, `kv_padding_bytes`, and
`kv_resident_bytes` fields describe persistent ownership.
`kv_transient_bytes` is the observed reusable CUDA-pool high water and
`kv_peak_bytes` is resident plus transient. The per-route layer counters show
native bodyless, native mixed, planned device-fallback, and CPU layers. These
fields are more precise than deriving cache memory from whole-process VRAM;
the separate CUDA/WDDM fields remain useful for reconciliation and spill
detection.

Overlay state uses a framed standard-memory section. Exact restore requires the
same structural group, resolved length, representation, and exact type. Native
exact state is carried by the ordinary body and does not serialize a duplicate
shadow. The extended full and sequence state APIs accept
`LLAMA_STATE_SEQ_FLAGS_BODY_ONLY` to deliberately omit overlay shadows; loading
that state into a tail-enabled context is valid, but the coverage API reports
`LLAMA_KV_TAIL_DEGRADED_BODY_ONLY_STATE` until new writes refill the recent
window. Server metrics expose requested/exact token totals, complete/partial/no
coverage group counts, and degraded-sequence counts.

KVarN state version 15 stores sequence-selective logical compressed record
groups, compact exact payloads, selected stage rows, and destination remapping
independently of ubatch workspace, so state may move between `ub=128` and
`ub=512`. Live checkpoint state may retain sealed history already owned by the
context; `LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED` exports every payload needed
after the source is removed. Compatible version 12 and 13 state remains
readable; version 11 is rejected rather than reinterpreting its old physical
workspace layout. Tail length, type, preset, rollback horizon, representation,
and structural-group mismatches fail closed.

Sequence state writes precision-tail manifest version 5, including exact source
cell/generation identities, exact-tail local slots, insertion order, the
per-sequence write cursor, the compact representation, and rollback horizon,
and supports host or on-device tensor transfer. Version 4 remains readable;
manifest version 2 remains readable for non-compact layouts, while version 1
restores conservative degraded provenance. Immediate body
membership and position changes after sequence copy are preserved; pending
exact rows materialize as one batch when state data is requested.

Restore publishes no tensor or metadata changes until the complete state frame
has validated. A truncated, corrupt, mismatched, or failed backend transfer is
cancelled. Deferred precision-tail copy failures propagate through immediate state
save and subsequent decode instead of being reported as successful.

Prompt-cache message boundaries do not reset the suffix. Standard and KVarN
state is sequence-selective in unified and non-unified layouts. The planner
records lexical, restorable, and committed token counts and restores target,
draft, and speculative state as one prepared transaction. Live slots and RAM
entries are compared by safe restorable tokens before existing tie-breaks.
Standard and recurrent caches keep upstream prompt batching; KVarN alone adds
its descriptor-boundary eligibility rule. RAM entries use self-contained
immutable state, are repeatably restorable, and clear an idle unified slot only
after successful admission. Tail length affects quality, memory, and transfer
cost, not logical prompt-cache eligibility.

KVarN durable prompt checkpoints remain on complete 128-token descriptor
boundaries for the current G128 presets. The transient live exact frontier may still service the
existing bounded speculative micro-rollback contract; it does not turn sealed
history into arbitrary-position records. Standard KV has no KVarN group
constraint and may restore any validated logical position. For standard caches
with a precision tail, a hot partial checkpoint references the still-live body
and transfers its logical manifest and exact overlay. The manifest remains
proportional to the logical prefix, so this is not a native sealed-block arena
or a strictly frontier-only operation. Copy-on-write sharing applies to
serialized checkpoint byte buffers, not native KV blocks. Self-contained RAM
state continues to own and transfer the body because it must survive source
removal.

Completion timing JSON includes `cache_lcp_n`, `cache_planned_n`,
`cache_reprocessed_n`, `cache_source`, and `cache_reason`. Prometheus exports
`prompt_cache_admission_*_total`, `prompt_cache_restore_*_total`,
`prompt_cache_accounted_bytes`, `n_busy_slots_per_decode`, and the
`kv_tail_*` coverage/degradation gauges. A nonzero restore-failure or degraded
tail metric is actionable rather than silently counted as a hit. Accounted
bytes are serialized payload accounting, not exact process-resident memory.

## DFlash and adaptive draft depth

The first five rows are upstream speculative controls with Bee-specific DFlash
behavior. The `--spec-dm-*` rows are Bee server additions.

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--spec-type draft-dflash` | `LLAMA_ARG_SPEC_TYPE` | `none` | Enables upstream DFlash. |
| `--spec-draft-model FNAME`, `-md FNAME` | `LLAMA_ARG_SPEC_DRAFT_MODEL` | Unused | Loads an upstream-format `dflash` draft GGUF. |
| `--spec-draft-n-max N` | `LLAMA_ARG_SPEC_DRAFT_N_MAX` | Upstream: `3`; omitted DFlash: `dflash.block_size - 1` | Sets the maximum draft depth. An explicit CLI or env value always wins; upstream clamps values above the drafter's trained limit. A block-16 drafter therefore defaults to 15 only when this setting is omitted. |
| `--spec-draft-n-min N` | `LLAMA_ARG_SPEC_DRAFT_N_MIN` | `0` | Sets the minimum number of draft tokens used by upstream speculation. |
| `--spec-draft-ubatch-size N`, `-ubd N` | `LLAMA_ARG_SPEC_DRAFT_UBATCH_SIZE` | `128` or larger for parallel DFlash/DSpark | Overrides the physical batch capacity of a model-backed draft context without changing target `-ub`. A smaller draft ubatch can reduce draft graph and workspace memory, but it can also reduce prompt catch-up throughput. |
| `--spec-draft-no-op-offload` | — | Inherit target setting | Disables automatic host-weight operation offload in the draft context only, so CPU draft weights can stay on CPU while target operation offload remains enabled. Global `--no-op-offload` still disables both contexts. |
| `--spec-draft-n-ubatch N` | `LLAMA_ARG_SPEC_DRAFT_N_UBATCH` | Same automatic policy when omitted | Upstream spelling for the same positive draft capacity. Explicit `0` inherits target `-ub`; it does not select Bee's omitted-option default. |
| `--spec-draft-p-min P`, `--draft-p-min P` | `LLAMA_ARG_SPEC_DRAFT_P_MIN` | `0.0` | Stops an individual greedy draft when its probability falls below `P`; this is independent of the profit controller. |
| `--spec-dm-controller MODE` | `LLAMA_ARG_SPEC_DM_CONTROLLER` | `profit` | `profit` adapts DFlash depth from measured cycle profit; `off` keeps the resolved or explicit maximum static. Other speculative modes are unchanged. |
| `--spec-dm-profit-min F` | `LLAMA_ARG_SPEC_DM_PROFIT_MIN` | `0.05` | Sets the minimum margin over the no-spec baseline before clearing disable dwell. Range: `0.0` to `0.50`. |
| `--spec-dm-profit-raise-margin F` | `LLAMA_ARG_SPEC_DM_PROFIT_RAISE_MARGIN` | `0.05` | Sets the relative profit margin required to raise draft depth. Range: `0.0` to `1.0`. |
| `--spec-dm-profit-lower-margin F` | `LLAMA_ARG_SPEC_DM_PROFIT_LOWER_MARGIN` | `0.05` | Sets the relative profit margin required to lower draft depth. Range: `0.0` to `1.0`. |
| `--spec-dm-profit-ewma-alpha F` | `LLAMA_ARG_SPEC_DM_PROFIT_EWMA_ALPHA` | `0.15` | Sets the EWMA weight for profit statistics. Range: `0.01` to `1.0`. |
| `--spec-dm-profit-min-samples N` | `LLAMA_ARG_SPEC_DM_PROFIT_MIN_SAMPLES` | `3` | Sets the samples required before a depth's profit statistics are ready. Range: `1` to `64`. |
| `--spec-dm-profit-warmup N` | `LLAMA_ARG_SPEC_DM_PROFIT_WARMUP` | `0` | Sets measured samples for each initial positive-depth probe. `0` uses `--spec-dm-profit-min-samples`; range: `0` to `64`. |
| `--spec-dm-profit-baseline-interval N` | `LLAMA_ARG_SPEC_DM_PROFIT_BASELINE_INTERVAL` | `1024` | Sets active controller cycles between no-spec baseline probes. `0` disables periodic probes; range: `0` to `4096`. |

Model-backed draft contexts inherit target `-b/--batch-size` as their logical
capacity. Without an explicit `--spec-draft-ubatch-size`, draft physical size
is 128; for DFlash/DSpark it grows to `max(128, parallel * (n_max + 1))`
to fit merged noise blocks. An explicit value is not raised automatically.
Existing context normalization caps it to the inherited logical size, so `-b`
must also fit a merged block. Explicit upstream `--spec-draft-n-ubatch 0`
inherits target `-ub` without automatic draft growth; the last explicit draft
ubatch option wins. Target `-ub/--ubatch-size` remains independent.
N-gram-only modes do not create a draft context.

## Reasoning loop guard

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--reasoning-loop-guard MODE` | `LLAMA_ARG_REASONING_LOOP_GUARD` | `force-close` | `off` disables checks, `force-close` asks the reasoning sampler to end hidden reasoning, and `stop` ends generation when a loop triggers. |
| `--reasoning-loop-min-tokens N` | `LLAMA_ARG_REASONING_LOOP_MIN_TOKENS` | `512` | Delays hidden-reasoning checks until `N` reasoning tokens have been seen. Must be non-negative and at least the minimum coverage. |
| `--reasoning-loop-window N` | `LLAMA_ARG_REASONING_LOOP_WINDOW` | `1024` | Sets the token-tail window inspected for repetition. Must be positive and at least the minimum coverage. |
| `--reasoning-loop-max-period N` | `LLAMA_ARG_REASONING_LOOP_MAX_PERIOD` | `128` | Sets the longest periodic loop checked. Must be positive and no more than one third of the window. |
| `--reasoning-loop-min-coverage N` | `LLAMA_ARG_REASONING_LOOP_MIN_COVERAGE` | `256` | Sets the repeated-token coverage required to trigger. Must be positive. |
| `--reasoning-loop-check-interval N` | `LLAMA_ARG_REASONING_LOOP_CHECK_INTERVAL` | `64` | Runs a check after each `N` accepted reasoning tokens. Must be positive. |
| `--reasoning-loop-interventions N` | `LLAMA_ARG_REASONING_LOOP_INTERVENTIONS` | `2` | Sets the maximum successful force-close interventions before a later trigger stops generation. Must be non-negative. |

## Realtime reasoning control

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| Chat request JSON `"reasoning_control": true` | — | `false` | Arms a live `/v1/chat/completions` request for external reasoning control. The chat template must expose a reasoning end sequence. |
| `POST /v1/chat/completions/control` with `{"id":"chatcmpl-...","action":"reasoning_end"}` | — | Disabled per request | Forces the armed completion's reasoning sampler toward its final-answer phase. Unknown or completed ids return a non-success result; `reasoning_end` is the only accepted action. |

## Presets

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--models-preset PATH` | `LLAMA_ARG_MODELS_PRESET` | Disabled | Loads an INI file containing model presets for router-server mode. Command-line values override values loaded from a preset. |
| Preset key `load-on-startup` | Preset-only | False when absent | A truthy value autoloads that model when router mode starts; the number of startup models may not exceed `--models-max`. |
| Preset key `stop-timeout` | Preset-only | `10` seconds | Force-kills a child model process after this many seconds of graceful shutdown. Invalid values fall back to 10. |

`GET /models` lists model identity, status, source, aliases, tags, and
capabilities. Matching upstream, each entry's `status` exposes the child argv
(`status.args`) and, for preset-backed models, the resolved INI preset
(`status.preset`) with sensitive options stripped; these may contain local
paths for custom-path preset models. It ignores former reload query parameters.
Refresh model sources
with `POST /models/reload`; when `--api-key` is configured this mutation
requires the same `Authorization: Bearer ...` or `X-Api-Key` authentication as
other non-public routes. `--hf-token` is a sensitive option: router children
receive it through `HF_TOKEN`, never through argv or serialized presets.

See [INI presets](preset.md) for syntax, inheritance, remote presets, and a Bee
configuration example.

## KLD measurement

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--save-all-logits FNAME`, `--kl-divergence-base FNAME` | — | Unused | Without `--kl-divergence`, writes the base run's compressed log probabilities to `FNAME`. |
| `--kl-divergence` | — | Off | Compares the current run with the file supplied by `--kl-divergence-base` and returns a nonzero exit code on read or evaluation failure. |
| `--ppl-full` | N/A | Off | Scores all N-1 next-token targets, including remainder and context-boundary targets. Requires `-f` and a logits file; incompatible with `--chunks`, `--ppl-stride`, and task scoring. |
| `--kld-token-output FILE` | N/A | Unused | Writes ordered per-token TSV for `--ppl-full`: input index, context position, target token, KLD, base/candidate NLL, and top-1 agreement. Reference-writing runs mark unavailable comparison fields `NA`. |

Use the same corpus, context, logical batch, and physical ubatch for both KLD legs.
Full-corpus mode tokenizes once with special tokens, resets state every context,
and uses no overlap or per-context BOS replacement. Its compact reference
retains the full vocabulary log-probability range and uses a separate format
from legacy KLD files. With a BF16 baseline, the comparison direction is
`KL(P_BF16 || P_candidate)` over the full vocabulary. Run a matched BF16
self-comparison to measure the compact-reference floor; the reference is not
lossless. Header validation checks context, vocabulary, and tokens, not all
runtime settings, so keep tokenizer/model settings matched as well.

## CUDA FlashAttention build policy

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `-DGGML_CUDA_FA_ALL_QUANTS=ON` | — | Off | Expands the CUDA vector matrix from 50 to all 169 standard cache pairs and, when `GGML_CUDA_KVARN=ON`, KVarN fast-decode instances from 15 balanced pairs to all 36 ordered bit pairs. Valid KVarN pairs outside the fast matrix use descriptor-native MMA. |
| `-DGGML_CUDA_KVARN=ON/OFF` | — | On | Compiles or omits the shared CUDA/HIP KVarN kernels and CUDA native-attention template instances. When enabled, `GGML_CUDA_FA_ALL_QUANTS` selects 15 default or all 36 CUDA fast-decode pairs. CUDA devices without the specialized Turing MMA contract use the portable direct-record route when their warp, thread-block, shared-memory, head-dimension, and tail-type capabilities pass. |

Release packages are built with CUDA 12.4 and 13.1. CUDA 12.4 can emit the
Maxwell, Pascal, and Volta PTX targets used by the portable KVarN route; CUDA
13.1 covers Turing and newer architectures. The release workflow no longer has
an exhaustive per-architecture CUDA compile gate. For a local or CI build,
select the intended target explicitly with `CMAKE_CUDA_ARCHITECTURES` when the
build host cannot detect it. Pre-Turing support remains runtime-unqualified
until matching real devices pass the KVarN parity, memory, and model-smoke
tests.

## Adaptive pure-prefix disk restore

`LLAMA_ADAPTIVE_DIRECT_PURE_DISK_RESTORE=1` opts into restoring an eligible
pure KVarN disk prefix directly after selecting the XXXL mixed profile. The
prefix must be entirely within the configured local split P. Snapshot identity,
layout, integrity and memory admission remain checked by the existing restore
path; a rejected snapshot remains a cache miss. With the option unset, or when
the prefix extends beyond P, the existing staged-restore behavior is retained.
This option does not enable native Xbox overflow snapshots.

## CUDA/HIP dequant matvec knobs

| Env var | Default | Behavior |
|---|---|---|
| `GGML_CUDA_DQ_MMV` | Arch default (on for RDNA3.5) | `0` forces the K-quant dequant-float matvec off, `1` forces it on. Unset or anything else warns (when set) and keeps the arch default. |
| `GGML_CUDA_DQ_Q6K` | Arch default (on for RDNA3.5) | Same `0`/`1`/arch-default semantics for the Q6_K dequant-float matvec arm. |
| `GGML_CUDA_DQ_ROWS` | `1` | Rows per block for the dequant matvec kernels. Only `1`/`2`/`4`/`8` are instantiated; anything else warns and uses `1`. |

## Experimental TCP FP8 codec placement

For negotiated native KVarN4 bulk attention with E5M2 FP8 on the wire,
`GGML_RKVA_CUDA_FP8` selects the host codec placement:

| Value | Placement |
|---|---|
| `0` | CPU orchestration and codec through the existing scheduler copies. |
| `1` or unset | Existing CUDA-capable path for all supported range sizes. |
| `prefill` | CUDA-capable path only for whole ranges with more than nine queries; CPU for one through nine. |

`prefill` names the existing native serial-prefix protocol bucket; it does not
detect the semantic request phase. A prompt tail of nine or fewer queries uses
CPU, while a verification batch larger than nine uses CUDA. The decision uses
the complete range before its eight-query wire segments are assembled.

This option does not change the negotiated FP8 wire format, K/V producer,
causal masks, WAIT synchronization or rollback contracts. In `prefill` mode,
a reserved, retired slot releases its private CUDA codec context upon entering
the CPU bucket. Pinned network buffers retain capacity; other running slots
are untouched. A later GPU-sized request recreates that private context once.
Scratch grows within each GPU phase. Mixed MTP bucket performance is unqualified.
A failed codec helper requires a fresh backend; reconnect cannot recycle its
slot buffers. Actual device-loss/destructor fault handling remains a separate
qualification gate. Keep the setting fixed for
the process lifetime and restart serving to change it. Explicit `prefill`
does not change the existing `0`/`1` defaults or select a policy from timings.

`--remote-attn-wire-format fp8_e4m3fn` opts into the separate E4M3FN wire
for Q and OUT. It requires an explicit native `--remote-attn-format` (`kvarn4`,
`q4_0`, `saw_int4`, `turboquant_nc`, `q4_1`, or `iq4_nl`), a TCP `--remote-attn HOST:PORT`
position split, and an RKVA v3 peer advertising E4 for that exact storage
layout. An unavailable or incompatible peer fails instead of falling back to
Vulkan, F32, E5 or another KV quantizer. The default remains unchanged.

KVarN4 keeps its existing E4 CPU/GPU codec routes: Q rounds directly from
F32 and OUT rounds through F16. Native-row Q4_0/SAW/NC/Q4_1/IQ4_NL use the Xbox CPU
codec for E4, with direct F32-to-E4 round-to-nearest-even for Q and OUT;
the existing E5 GPU codec is not used to reinterpret E4. Finite overflow
saturates at 448, NaNs/infinities are rejected, and LSE remains F32 with
zero OUT / negative-infinite LSE required for an empty remote prefix.
KV row sizes, quantizers, SAW BDR16 and NC WHT256 are unchanged.

These native-row layouts support bulk, async local/remote overlap, and the
opt-in `GGML_RKVA_TCP_PREFETCH=1` two-frame pipeline with E4 as well as E5.
CPU loopback tests exercise negotiation, actual host producers/codecs, framing,
queue controls and failure handling. They do not qualify Windows/UWP compilation,
D3D12 attention correctness, Xbox runtime, model quality or performance.
Native-row snapshots remain unsupported; KVarN snapshots retain their own
negotiated capabilities and validation. Q4_1/IQ4_NL additionally require the
host/server experimental gates described in [the 4-bit wire matrix](rkva-4bit-wire-matrix.md);
E4 does not bypass these gates.

`GGML_RKVA_CUDA_SINGLETON_FASTPATH=1` is a separate, default-off host
bookkeeping experiment. Keep it fixed for the process lifetime. It only skips
CUDA compute-time graph-state lookup for a stable-identity graph containing
exactly one compute-marked, synchronous native FP8 REMOTE_ATTN range with one
through nine queries. WAIT, asynchronous, mixed, projected and nondefault-stream
graphs, or a backend with configured concurrent events, use the existing path.
Memory-pressure checks and the existing direct
executor (including producer events and failure cleanup) remain in place.

This flag does not change codec placement: with `GGML_RKVA_CUDA_FP8=prefill`,
one-through-nine-query ranges still run on CPU and do not qualify. Use the
existing CUDA-capable placement only for the corresponding experimental A/B;
do not replace the qualified hybrid baseline. Adjacent model-compute graphs,
wire bytes and codec kernels are unchanged. Earlier graph optimization may still
create graph state; this flag does not eliminate all graph-state creation. The trace counter
`cuda_remote_singleton_fastpath` reports eligible dispatches; reduced bookkeeping
is not evidence of a throughput improvement. GPU correctness and trace-off
performance qualification are required before enabling this in serving.

## Migration from earlier versions

| Earlier spelling or surface | v0.4.0 behavior | Replacement |
|---|---|---|
| Target cache `turbo2`, `turbo3`, `turbo4`, or `_tcq` variants | Warns and redirects by width to `kvarn2`, `kvarn3`, or `kvarn4`. | Use the `kvarnN` name directly. |
| Draft cache `turbo2`, `turbo3`, `turbo4`, or `_tcq` variants | Warns and redirects by width to `kvarn2`, `kvarn3`, or `kvarn4`; runtime accepts them only on the supported draft-owned MTP route. | Use the `kvarnN` name for supported MTP, or an ordinary q-cache name for other draft modes. |
| TurboQuant/TCQ GGUF cache formats and TQ3/TQ4 weight formats | Unsupported; legacy TQ file-type ids fail with a re-quantization error. | Re-quantize from source into a retained format. |
| `--spec-type dflash` | Rejected as an unknown speculative type. | `--spec-type draft-dflash` |
| `copyspec`, `suffix`, or `recycle` speculative types | Rejected with a migration error. | Use `draft-dflash` or an upstream n-gram mode. |
| `--draft`, `--draft-n`, `--draft-max` | Rejected as removed. | `--spec-draft-n-max` or `--spec-ngram-mod-n-max` |
| `--draft-min`, `--draft-n-min` | Rejected as removed. | `--spec-draft-n-min` or `--spec-ngram-mod-n-min` |
| `--spec-dflash-default`, `--dflash-max-slots`, `--tree-budget`, `--draft-topk`, `--draft-model`, `--spec-replace`, `--spec-draft-replace` | Removed with the fork DFlash verifier and tree paths. | Use upstream `--spec-*` controls where an equivalent exists. |
| `--spec-dflash-cross-ctx`, `--spec-branch-budget`, `--spec-draft-temp`, `GGML_DFLASH_*` | Removed with the fork ring, capture, and verifier implementation. | No direct replacement. |
| `GGML_CUDA_FA_HALF_QUANTS` | Removed. | Use the default matrix or `GGML_CUDA_FA_ALL_QUANTS=ON`. |
| `GGML_CUDA_KVARN_FA`, `GGML_CUDA_KVARN_FAST_DECODE_ALL_PAIRS` | Removed. | Use the default-on `GGML_CUDA_KVARN`; `GGML_CUDA_FA_ALL_QUANTS` selects 15 or 36 fast-decode pairs. |


For original-precision F16 overflow on Xbox, pair the standard companion types:
`--remote-attn-cache-type-k f16 --remote-attn-cache-type-v f16`, with TCP
position splitting and `GGML_RKVA_RANGE_STORAGE=f16` (or `auto`). New projected
K/V are rounded directly to F16 once, mirrored on CPU for native state replay,
and uploaded byte-for-byte. The local CUDA prefix remains KVarN4. Selecting
only F16 wire storage while retaining a Q4/Q8 companion is still an expansion
of that quantized source, not an original-F16 cache.
