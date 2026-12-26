#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-saw-int4.h"
#include "repack.h"
#include "traits.h"
#include "ggml-impl.h"
#include "amx/amx.h"
#include "ops.h"
#include "ggml-cpu-impl.h"
#include "ggml-kvarn-cpu-store.h"

#ifdef GGML_USE_EXL3
#include "exl3-ops.h"
#endif

#include <cctype>
#include <limits>
#include <string>
#include <vector>

#ifdef GGML_USE_CPU_HBM
#    include "hbm.h"
#endif

#ifdef GGML_USE_CPU_KLEIDIAI
#    include "kleidiai/kleidiai.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <unistd.h>
#endif

#if defined(__APPLE__)
#    include <sys/sysctl.h>
#    include <sys/types.h>
#endif

// ggml-backend interface

std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types() {
    static std::vector<ggml_backend_buffer_type_t> bufts = []() {
        std::vector<ggml_backend_buffer_type_t> bufts;

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
        if (ggml_backend_amx_buffer_type()) {
            bufts.push_back(ggml_backend_amx_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
        if (ggml_backend_cpu_riscv64_spacemit_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_riscv64_spacemit_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_KLEIDIAI
        if (ggml_backend_cpu_kleidiai_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_kleidiai_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_REPACK
        if (ggml_backend_cpu_repack_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_repack_buffer_type());
        }
#endif

        return bufts;
    }();

    return bufts;
}

static ggml_backend_buffer_type_t * ggml_backend_cpu_device_get_extra_buffers_type(ggml_backend_dev_t device) {
    static std::vector<ggml_backend_buffer_type_t> extra_bufts = [] {
        std::vector<ggml_backend_buffer_type_t> bufts = ggml_backend_cpu_get_extra_buffer_types();
        bufts.push_back(nullptr);
        return bufts;
    }();

    return extra_bufts.data();

    GGML_UNUSED(device);
}

static bool ggml_backend_cpu_is_extra_buffer_type(ggml_backend_buffer_type_t buft) {
    for (auto * extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra == buft) {
            return true;
        }
    }
    return false;
}

// CPU backend - backend (stream)

struct ggml_backend_cpu_context {
    int                 n_threads;
    ggml_threadpool_t   threadpool;

    uint8_t *           work_data;
    size_t              work_size;

    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    bool                use_ref;  // use reference implementation
};

static const char * ggml_backend_cpu_get_name(ggml_backend_t backend) {
    return "CPU";

    GGML_UNUSED(backend);
}

static void ggml_backend_cpu_free(ggml_backend_t backend) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;
    delete[] cpu_ctx->work_data;
    delete cpu_ctx;
    delete backend;
}

struct ggml_backend_plan_cpu {
    struct ggml_cplan cplan;
    struct ggml_cgraph cgraph;
};

// A caller may invoke the backend directly without consulting supports_op.
// Preflight custom cache nodes so unsupported CPU operations return a status
// even when callers do not first query supports_op.
static bool ggml_backend_cpu_custom_cache_graph_supported(ggml_backend_t backend, const ggml_cgraph * graph) {
    const auto is_custom_cache = [](ggml_type type) {
        return type == GGML_TYPE_SAW_INT4 || type == GGML_TYPE_TQNC_K || type == GGML_TYPE_TQNC_V;
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_SET_ROWS && node->type == GGML_TYPE_SAW_INT4 &&
                ggml_get_op_params_i32(node, GGML_SET_ROWS_OP_PARAM_SAW_CHECKED) != 0) return false;
        bool touches_custom_cache = is_custom_cache(node->type);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            touches_custom_cache = touches_custom_cache || (node->src[j] && is_custom_cache(node->src[j]->type));
        }
        if (touches_custom_cache && !ggml_backend_dev_supports_op(ggml_backend_get_device(backend), node)) return false;
    }
    return true;
}

static ggml_backend_graph_plan_t ggml_backend_cpu_graph_plan_create(ggml_backend_t backend, const struct ggml_cgraph * cgraph) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;

    if (!ggml_backend_cpu_custom_cache_graph_supported(backend, cgraph)) return nullptr;

    struct ggml_backend_plan_cpu * cpu_plan = new ggml_backend_plan_cpu;

    cpu_plan->cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);
    cpu_plan->cgraph = *cgraph; // FIXME: deep copy

    if (cpu_plan->cplan.work_size > 0) {
        cpu_plan->cplan.work_data = new uint8_t[cpu_plan->cplan.work_size];
        if (cpu_plan->cplan.work_data == NULL) {
            delete cpu_plan;
            return NULL;
        }
    }

    cpu_plan->cplan.abort_callback      = cpu_ctx->abort_callback;
    cpu_plan->cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cpu_plan->cplan.use_ref             = cpu_ctx->use_ref;

    return cpu_plan;
}

static void ggml_backend_cpu_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    struct ggml_backend_plan_cpu * cpu_plan = (struct ggml_backend_plan_cpu *)plan;

    delete[] cpu_plan->cplan.work_data;
    delete cpu_plan;

    GGML_UNUSED(backend);
}

static enum ggml_status ggml_backend_cpu_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    struct ggml_backend_plan_cpu * cpu_plan = (struct ggml_backend_plan_cpu *)plan;

    if (!ggml_backend_cpu_custom_cache_graph_supported(backend, &cpu_plan->cgraph)) return GGML_STATUS_FAILED;

    return ggml_graph_compute(&cpu_plan->cgraph, &cpu_plan->cplan);
}

static enum ggml_status ggml_backend_cpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;

    if (!ggml_backend_cpu_custom_cache_graph_supported(backend, cgraph)) return GGML_STATUS_FAILED;

    struct ggml_cplan cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);

    if (cpu_ctx->work_size < cplan.work_size) {
        delete[] cpu_ctx->work_data;
        cpu_ctx->work_data = new uint8_t[cplan.work_size];
        if (cpu_ctx->work_data == NULL) {
            cpu_ctx->work_size = 0;
            return GGML_STATUS_ALLOC_FAILED;
        }
        cpu_ctx->work_size = cplan.work_size;
    }
    cplan.work_data = (uint8_t *)cpu_ctx->work_data;

    cplan.abort_callback      = cpu_ctx->abort_callback;
    cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cplan.use_ref             = cpu_ctx->use_ref;

    return ggml_graph_compute(cgraph, &cplan);
}

static const struct ggml_backend_i ggml_backend_cpu_i = {
    /* .get_name                = */ ggml_backend_cpu_get_name,
    /* .free                    = */ ggml_backend_cpu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ ggml_backend_cpu_graph_plan_create,
    /* .graph_plan_free         = */ ggml_backend_cpu_graph_plan_free,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ ggml_backend_cpu_graph_plan_compute,
    /* .graph_compute           = */ ggml_backend_cpu_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_cpu_guid(void) {
    static ggml_guid guid = { 0xaa, 0x67, 0xc7, 0x43, 0x96, 0xe6, 0xa3, 0x8a, 0xe3, 0xaf, 0xea, 0x92, 0x36, 0xbc, 0xfc, 0x89 };
    return &guid;
}

ggml_backend_t ggml_backend_cpu_init(void) {
    // initialize CPU backend now to avoid slowing the first graph computation
    ggml_cpu_init();

    struct ggml_backend_cpu_context * ctx = new ggml_backend_cpu_context;
    if (ctx == NULL) {
        return NULL;
    }

    ctx->n_threads           = GGML_DEFAULT_N_THREADS;
    ctx->threadpool          = NULL;
    ctx->work_data           = NULL;
    ctx->work_size           = 0;
    ctx->abort_callback      = NULL;
    ctx->abort_callback_data = NULL;
    ctx->use_ref             = false;

    ggml_backend_t cpu_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cpu_guid(),
        /* .iface   = */ ggml_backend_cpu_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ ctx,
    };

    if (cpu_backend == NULL) {
        delete ctx;
        return NULL;
    }

    return cpu_backend;
}

bool ggml_backend_is_cpu(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cpu_guid());
}

void ggml_backend_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->n_threads = n_threads;
}

void ggml_backend_cpu_set_threadpool(ggml_backend_t backend_cpu, ggml_threadpool_t threadpool) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;

    if (ctx->threadpool && ctx->threadpool != threadpool) {
        // already had a different threadpool, pause/suspend it before switching
        ggml_threadpool_pause(ctx->threadpool);
    }
    ctx->threadpool = threadpool;
}

void ggml_backend_cpu_set_abort_callback(ggml_backend_t backend_cpu, ggml_abort_callback abort_callback, void * abort_callback_data) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = abort_callback_data;
}

void ggml_backend_cpu_set_use_ref(ggml_backend_t backend_cpu, bool use_ref) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->use_ref = use_ref;
}

// CPU backend - device

struct ggml_backend_cpu_device_context {
    std::string description = "CPU";

    ggml_backend_cpu_device_context() {
#ifdef __APPLE__
        size_t len = 0;
        if (!sysctlbyname("machdep.cpu.brand_string", NULL, &len, NULL, 0)) {
            description.resize(len);
            sysctlbyname("machdep.cpu.brand_string", &description[0], &len, NULL, 0); // NOLINT
        }
#elif defined(__linux__)
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char buf[1024];
            while (fgets(buf, sizeof(buf), f)) {
                if (strncmp(buf, "model name", 10) == 0) {
                    char * p = strchr(buf, ':');
                    if (p) {
                        p++;
                        while (std::isspace(*p)) {
                            p++;
                        }
                        while (std::isspace(p[strlen(p) - 1])) {
                            p[strlen(p) - 1] = '\0';
                        }
                        description = p;
                        break;
                    }
                }
            }
            fclose(f);
        }
#elif defined(_WIN32) && (!defined(WINAPI_FAMILY) || WINAPI_FAMILY_PARTITION(WINAPI_PARTITION_DESKTOP))
        HKEY hKey;
        if (RegOpenKeyEx(HKEY_LOCAL_MACHINE,
                        TEXT("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"),
                        0,
                        KEY_READ,
                        &hKey) == ERROR_SUCCESS) {
            DWORD cpu_brand_size = 0;
            if (RegQueryValueExA(hKey,
                                "ProcessorNameString",
                                NULL,
                                NULL,
                                NULL,
                                &cpu_brand_size) == ERROR_SUCCESS) {
                description.resize(cpu_brand_size);
                if (RegQueryValueExA(hKey,
                                    "ProcessorNameString",
                                    NULL,
                                    NULL,
                                    (LPBYTE)&description[0], // NOLINT
                                    &cpu_brand_size) == ERROR_SUCCESS) {
                    if (description.find('\0') != std::string::npos) {
                        description.resize(description.find('\0'));
                    }
                }
            }
            RegCloseKey(hKey);
        }
#endif
    }
};

static const char * ggml_backend_cpu_device_get_name(ggml_backend_dev_t dev) {
    return "CPU";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_cpu_device_get_description(ggml_backend_dev_t dev) {
    struct ggml_backend_cpu_device_context * ctx = (struct ggml_backend_cpu_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_cpu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    *total = status.ullTotalPhys;
    *free = status.ullAvailPhys;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    *total = pages * page_size;

    // "free" system memory is ill-defined, for practical purposes assume that all of it is free:
    *free = *total;
#endif // _WIN32

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_cpu_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_cpu_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_cpu_device_get_name(dev);
    props->description = ggml_backend_cpu_device_get_description(dev);
    props->type        = ggml_backend_cpu_device_get_type(dev);
    ggml_backend_cpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_cpu_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    return ggml_backend_cpu_init();

    GGML_UNUSED(dev);
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type();

    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_cpu_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);

    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static bool ggml_backend_cpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];

    const auto kvarn_view_base = [](const struct ggml_tensor * t) {
        if (t == nullptr || t->op != GGML_OP_PERMUTE ||
                ggml_get_op_params_i32(t, 0) != 0 ||
                ggml_get_op_params_i32(t, 1) != 2 ||
                ggml_get_op_params_i32(t, 2) != 1 ||
                ggml_get_op_params_i32(t, 3) != 3) {
            return (const struct ggml_tensor *) nullptr;
        }
        t = t->src[0];
        if (t != nullptr && t->op == GGML_OP_RESHAPE) {
            t = t->src[0];
        }
        return t != nullptr && t->op == GGML_OP_KVARN_VIEW ? t : nullptr;
    };

    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE || op->op == GGML_OP_KVARN_VIEW) {
        return true;
    }

    bool touches_saw = op->type == GGML_TYPE_SAW_INT4;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        touches_saw = touches_saw || (op->src[i] && op->src[i]->type == GGML_TYPE_SAW_INT4);
    }
    if (touches_saw) {
        // CPU SAW is a restricted codec; do not advertise generic operations
        // that can reach an unsupported dispatch or an unsafe reshape copy.
        const auto dense_span = [](const ggml_tensor * t, size_t & span) {
            if (!t || t->ne[0] <= 0 || t->ne[0] % ggml_blck_size(t->type) != 0 ||
                    t->ne[0] > std::numeric_limits<int>::max() - GGML_MAX_N_THREADS ||
                    t->nb[0] != ggml_type_size(t->type)) return false;
            uint64_t size = uint64_t(t->ne[0] / ggml_blck_size(t->type)) * ggml_type_size(t->type);
            for (int i = 1; i < GGML_MAX_DIMS; ++i) {
                if (t->ne[i] <= 0 || t->ne[i] > std::numeric_limits<int>::max() - GGML_MAX_N_THREADS ||
                        (t->ne[i] != 1 && t->nb[i] != size) ||
                        size > std::numeric_limits<uint32_t>::max() / uint64_t(t->ne[i])) return false;
                size *= uint64_t(t->ne[i]);
            }
            if (size > std::numeric_limits<uint32_t>::max()) return false;
            span = size_t(size);
            return true;
        };
        const auto safe_dense = [&](const ggml_tensor * t, size_t & span) {
            if (!dense_span(t, span)) return false;
            if (!t->view_src) return true;
            size_t base_span = 0;
            return !t->view_src->view_src && t->view_src->type == t->type &&
                dense_span(t->view_src, base_span) && t->view_offs % ggml_type_size(t->type) == 0 &&
                t->view_offs <= base_span && span <= base_span - t->view_offs;
        };
        if (op->op == GGML_OP_CPY || op->op == GGML_OP_DUP || op->op == GGML_OP_CONT) {
            size_t src_span = 0, dst_span = 0, target_span = 0;
            if (!src0 || !ggml_are_same_shape(src0, op) || !safe_dense(src0, src_span) ||
                    !safe_dense(op, dst_span) ||
                    (op->op == GGML_OP_CPY && (!src1 || src1->type != op->type ||
                        !ggml_are_same_shape(src1, op) || !safe_dense(src1, target_span)))) return false;
            const bool same_saw = src0->type == GGML_TYPE_SAW_INT4 && op->type == GGML_TYPE_SAW_INT4;
            const bool to_saw = op->type == GGML_TYPE_SAW_INT4 &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
            const bool from_saw = src0->type == GGML_TYPE_SAW_INT4 && op->type == GGML_TYPE_F32;
            if (!same_saw && !to_saw && !from_saw) return false;
            const auto overlaps = [](uintptr_t a, size_t na, uintptr_t b, size_t nb) {
                return a <= b ? b - a < na : a - b < nb;
            };
            const ggml_tensor * src_base = src0->view_src ? src0->view_src : src0;
            const ggml_tensor * dst_base = op->view_src ? op->view_src : op;
            if ((src_base == dst_base && overlaps(src0->view_src ? src0->view_offs : 0, src_span,
                                                 op->view_src ? op->view_offs : 0, dst_span)) ||
                    (src0->data && op->data && overlaps(reinterpret_cast<uintptr_t>(src0->data), src_span,
                                                        reinterpret_cast<uintptr_t>(op->data), dst_span))) return false;
        } else if (op->op == GGML_OP_SET_ROWS) {
            if (op->type != GGML_TYPE_SAW_INT4 || !src0 || !src1 || !src2 ||
                    src2->type != GGML_TYPE_SAW_INT4 || !ggml_are_same_shape(src2, op) || op->src[3] || op->src[4] ||
                    ggml_get_op_params_i32(op, GGML_SET_ROWS_OP_PARAM_SAW_CHECKED) != 0 ||
                    (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
                    (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) ||
                    src0->ne[0] != op->ne[0] || src0->ne[0] <= 0 || src0->ne[0] % 256 != 0 ||
                    src0->ne[0] > std::numeric_limits<int>::max() - GGML_MAX_N_THREADS ||
                    src0->ne[2] != op->ne[2] || src0->ne[3] != op->ne[3] ||
                    src1->ne[0] != src0->ne[1] || src1->ne[1] <= 0 || src1->ne[2] <= 0 ||
                    src0->ne[2] % src1->ne[1] != 0 || src0->ne[3] % src1->ne[2] != 0 ||
                    src1->ne[3] != 1 || src1->nb[0] != ggml_type_size(src1->type) ||
                    !ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(op)) return false;
        } else if (op->op == GGML_OP_FLASH_ATTN_EXT) {
            if (!src0 || !src1 || !src2 || src0->type == GGML_TYPE_SAW_INT4 ||
                    src1->type == GGML_TYPE_SAW_INT4 || src2->type != GGML_TYPE_SAW_INT4 ||
                    src2->ne[0] <= 0 || src2->ne[0] % 256 != 0 ||
                    src2->nb[0] != ggml_type_size(GGML_TYPE_SAW_INT4) || op->src[5]) return false;
            for (int i = 3; i < GGML_MAX_SRC; ++i) if (op->src[i] && op->src[i]->type == GGML_TYPE_SAW_INT4) return false;
        } else {
            return false;
        }
    }

    // NC's CPU row codecs abort on malformed metadata and most generic CPU
    // operations do not implement the format. Admit only a raw, contiguous
    // same-type copy; it never interprets the metadata or invokes a codec.
    const auto is_tqnc = [](ggml_type type) {
        return type == GGML_TYPE_TQNC_K || type == GGML_TYPE_TQNC_V;
    };
    bool touches_tqnc = is_tqnc(op->type);
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        touches_tqnc = touches_tqnc || (op->src[i] && is_tqnc(op->src[i]->type));
    }
    bool tqnc_raw_copy = false;
    if (touches_tqnc) {
        const auto contiguous_span = [&](const ggml_tensor * t, size_t & span) {
            if (!t || !is_tqnc(t->type) || t->ne[0] <= 0 || t->ne[0] % 256 != 0) return false;
            const size_t bytes_per_block = ggml_type_size(t->type);
            if (t->nb[0] != bytes_per_block ||
                uint64_t(t->ne[0]) > std::numeric_limits<size_t>::max() / (sizeof(float) * GGML_MAX_N_THREADS)) return false;
            uint64_t blocks = uint64_t(t->ne[0] / 256);
            // The raw CPU copy implementation uses int block/worker indices.
            constexpr uint64_t max_blocks = uint64_t(std::numeric_limits<int>::max()) - GGML_MAX_N_THREADS;
            if (blocks > max_blocks || blocks > std::numeric_limits<size_t>::max() / bytes_per_block) return false;
            span = size_t(blocks) * bytes_per_block;
            for (int i = 1; i < GGML_MAX_DIMS; ++i) {
                if (t->ne[i] <= 0 || (t->ne[i] != 1 && t->nb[i] != span)) return false;
                const uint64_t dim = uint64_t(t->ne[i]);
                if (dim > max_blocks / blocks || dim > std::numeric_limits<size_t>::max() / span) return false;
                blocks *= dim;
                span *= size_t(dim);
            }
            return true;
        };
        const auto safe_contiguous = [&](const ggml_tensor * t, size_t & span) {
            if (!contiguous_span(t, span)) return false;
            if (!t->view_src) return true;
            // GGML normally flattens nested views to an absolute base/offset.
            // Refuse manually constructed chains rather than guessing bounds.
            const ggml_tensor * base = t->view_src;
            size_t base_span = 0;
            if (base->view_src || base->type != t->type || !contiguous_span(base, base_span)) return false;
            return t->view_offs % ggml_type_size(t->type) == 0 && t->view_offs <= base_span &&
                   span <= base_span - t->view_offs;
        };
        size_t src_span = 0, dst_span = 0, target_span = 0;
        tqnc_raw_copy = (op->op == GGML_OP_CPY || op->op == GGML_OP_DUP || op->op == GGML_OP_CONT) &&
            src0 && is_tqnc(op->type) && src0->type == op->type && ggml_are_same_shape(src0, op) &&
            safe_contiguous(src0, src_span) && safe_contiguous(op, dst_span) &&
            (op->op != GGML_OP_CPY || (src1 && src1->type == op->type && ggml_are_same_shape(src1, op) &&
                                       safe_contiguous(src1, target_span)));
        if (tqnc_raw_copy) {
            const auto overlaps = [](size_t a, size_t b, size_t n) { return (a <= b ? b - a : a - b) < n; };
            const ggml_tensor * src_base = src0->view_src ? src0->view_src : src0;
            const ggml_tensor * dst_base = op->view_src ? op->view_src : op;
            if ((src_base == dst_base && overlaps(src0->view_src ? src0->view_offs : 0,
                                                 op->view_src ? op->view_offs : 0, src_span)) ||
                (src0->data && op->data && overlaps(reinterpret_cast<uintptr_t>(src0->data),
                                                     reinterpret_cast<uintptr_t>(op->data), src_span))) {
                tqnc_raw_copy = false;
            }
        }
        if (!tqnc_raw_copy) return false;
    }

    // Remote attention is computed on the CPU backend (pinned like offload_kqv):
    // the RPC to the remote KV+attention server runs inside compute_forward.
    if (op->op == GGML_OP_REMOTE_ATTN) {
        return true;
    }

    // check extra buffer types
    // note: only the first sources are checked for extra buffer types to reduce overhead, increase if necessary
    for (int i = 0; i < 4; i++) {
        if (op->src[i] && op->src[i]->buffer &&
            ggml_backend_cpu_is_extra_buffer_type(op->src[i]->buffer->buft)) {
            auto * buf_extra = (ggml::cpu::extra_buffer_type *) op->src[i]->buffer->buft->context;
            return buf_extra->supports_op(dev, op);
        }
    }

    if (tqnc_raw_copy) return true;

    switch (op->op) {
        case GGML_OP_CUSTOM: {
            const char * id = ggml_internal_op_id(op);
            return id == NULL || ggml_cpu_internal_op_supported(id);
        }
        case GGML_OP_CPY:
        case GGML_OP_SET_ROWS:
            // The NC row trait has no recoverable error channel on CPU.
            if (op->type == GGML_TYPE_TQNC_K || op->type == GGML_TYPE_TQNC_V) return false;
            if (op->op == GGML_OP_SET_ROWS && op->type == GGML_TYPE_SAW_INT4 &&
                    ggml_get_op_params_i32(op, GGML_SET_ROWS_OP_PARAM_SAW_CHECKED) != 0) return false;
            return
                op->type != GGML_TYPE_IQ3_XXS &&
                op->type != GGML_TYPE_IQ3_S   &&
                op->type != GGML_TYPE_IQ2_XXS &&
                op->type != GGML_TYPE_IQ2_XS  &&
                op->type != GGML_TYPE_IQ2_S   &&
                op->type != GGML_TYPE_IQ1_S   &&
                op->type != GGML_TYPE_IQ1_M; // missing type_traits.from_float
        case GGML_OP_KVARN_STORE:
        case GGML_OP_KVARN_MATERIALIZE:
            return true;
        case GGML_OP_MUL_MAT:
            if (src0->type == GGML_TYPE_SAW_INT4 || src0->type == GGML_TYPE_TQNC_K ||
                    src0->type == GGML_TYPE_TQNC_V) {
                return false;
            }
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
                // the hinted matmul is an FWHT of src1 for every src0 type, which reads F32 or F16 only;
                // with use_ref it takes the general path instead, so src1 has to pass the check below too
                return false;
            }
            // F16 in src1 is widened into the F32 work buffer, BF16 is widened or converted to vec_dot_type
            return src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                   src1->type == ggml_get_type_traits_cpu(src0->type)->vec_dot_type ||
                   (src1->type == GGML_TYPE_F16 && ggml_get_type_traits_cpu(src0->type)->vec_dot_type == GGML_TYPE_F32);
        case GGML_OP_MUL_MAT_ID:
            // src1 is converted to vec_dot_type from F32 or BF16 only
            return src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                   src1->type == ggml_get_type_traits_cpu(src0->type)->vec_dot_type;
        case GGML_OP_SOFT_MAX_BACK: {
            if (op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32) {
                return false;
            }
            float max_bias = 0.0f;

            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));

            return max_bias == 0.0f;
        }
        case GGML_OP_IM2COL_BACK:
            return src0->type == GGML_TYPE_F32 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
        case GGML_OP_GET_ROWS_BACK:
            return src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16;
        case GGML_OP_SCALE:
            return src0 != nullptr && src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT: {
            if (src0 == nullptr || src1 == nullptr || src2 == nullptr || src0->type != GGML_TYPE_F32 ||
                    !ggml_validate_flash_attn_ext_indexed_bias(op)) {
                return false;
            }
            const bool kvarn_k = kvarn_view_base(src1) != nullptr;
            const bool kvarn_v = kvarn_view_base(src2) != nullptr;
            if (kvarn_k || kvarn_v) {
                const int domain = ggml_get_op_params_i32(
                    op, GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_DOMAIN);
                // Test-only (env-gated, default OFF): the KVarN CPU FA below is
                // domain-agnostic (it decodes the records exactly as stored and
                // the graph owns the Q/V rotations and any O un-rotation), so
                // ROTATED_K_ORIGINAL_V is computable too. Production placement
                // never selects the CPU for these nodes; the gate only opens
                // for the msg57 structural-reference arm.
                static const bool allow_mixed_domain = [] {
                    const char * e = getenv("GGML_CPU_KVARN_ALLOW_MIXED_DOMAIN");
                    return e != nullptr && e[0] == '1' && e[1] == '\0';
                }();
                const bool rotated = domain == GGML_FLASH_ATTN_EXT_KVARN_DOMAIN_ROTATED ||
                    (domain == GGML_FLASH_ATTN_EXT_KVARN_DOMAIN_AUTO && src0->ne[1] == 1) ||
                    (allow_mixed_domain &&
                     domain == GGML_FLASH_ATTN_EXT_KVARN_DOMAIN_ROTATED_K_ORIGINAL_V);
                const bool tail_ok = op->src[5] == nullptr ||
                    (op->src[6] != nullptr && op->src[7] != nullptr &&
                     op->src[8] != nullptr && op->src[9] != nullptr &&
                     (op->src[5]->type == GGML_TYPE_F16 || op->src[5]->type == GGML_TYPE_BF16) &&
                     (op->src[6]->type == GGML_TYPE_F16 || op->src[6]->type == GGML_TYPE_BF16) &&
                     op->src[7]->type == GGML_TYPE_F16 &&
                     op->src[8]->type == GGML_TYPE_I32 &&
                     op->src[9]->type == GGML_TYPE_I32);
                return kvarn_k && kvarn_v && rotated && !ggml_flash_attn_ext_bias_is_indexed(op) &&
                    tail_ok &&
                    (src0->ne[0] == 64 || src0->ne[0] == 128 || src0->ne[0] == 256 || src0->ne[0] == 512) &&
                    src0->ne[0] == src1->ne[0] && src0->ne[0] == src2->ne[0] &&
                    src0->type == GGML_TYPE_F32 &&
                    src1->type == GGML_TYPE_F16 &&
                    src2->type == GGML_TYPE_F16 &&
                    op->type == GGML_TYPE_F32 &&
                    (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F16) &&
                    (op->src[4] == nullptr || op->src[4]->type == GGML_TYPE_F32);
            }

            ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(src1->type)->vec_dot_type;
            ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
            ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(src1->type)->vec_dot;
            ggml_to_float_t   const v_to_float     = ggml_get_type_traits(src2->type)->to_float;

            return q_to_vec_dot && kq_vec_dot && (src2->type == GGML_TYPE_F32 || v_to_float);
        }
        case GGML_OP_OUT_PROD:
            return (
                (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                    src1->ne[2] % src0->ne[2] == 0 && src1->ne[3] % src0->ne[3] == 0) ||
                (src0->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) &&
                    src0->ne[2] == src1->ne[2] && src0->ne[3] == src1->ne[3]) ||
                (ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 &&
                    src1->ne[2] % src0->ne[2] == 0 && src1->ne[3] % src0->ne[3] == 0)
            ) && op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT_LSE:
            // side-output node: src[0] is a FLASH_ATTN_EXT output that wrote
            // this buffer; nothing to compute here
            return op->type == GGML_TYPE_F32 && src0 != nullptr &&
                src0->op == GGML_OP_FLASH_ATTN_EXT && op->ne[3] == 1;
        case GGML_OP_CONV_2D:
            return ggml_is_contiguous(op->src[0]) &&
                   (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_CONV_3D:
            // the kernel is F32 or F16, the input is read as F32
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_IM2COL:
            // the result type picks the kernel, and only the F16 one reads an F16 input
            return (op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) ||
                   (op->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16));
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_SSM_SCAN:
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return ggml_get_op_params_i32(op, 0) == 1 || op->src[3]->ne[0] == 1;
        case GGML_OP_EXL3_MUL_MAT:
#ifdef GGML_USE_EXL3
            return ggml_cpu_exl3_supports_op(op);
#else
            return false;
#endif
        case GGML_OP_EXL3_GET_ROWS:
#ifdef GGML_USE_EXL3
            return ggml_cpu_exl3_get_rows_supports_op(op);
#else
            return false;
#endif
        case GGML_OP_EXL3_MUL_MAT_ID:
#ifdef GGML_USE_EXL3
            return ggml_cpu_exl3_mul_mat_id_supports_op(op);
#else
            return false;
#endif
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            // a BF16 src1 only with a BF16 src0 and result (no F32 + BF16 kernel yet, e.g. for a residual add)
            return src1->type != GGML_TYPE_BF16 || (src0->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16);
        case GGML_OP_RMS_NORM:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && op->type == src0->type;
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_PAD:
        case GGML_OP_ROLL:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ADD_REL_POS:
            // the kernels take an F32 src0 only
            return src0->type == GGML_TYPE_F32;
        case GGML_OP_ADD_ID:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32;
        case GGML_OP_SET:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_I32) && src1->type == src0->type;
        case GGML_OP_COUNT_EQUAL:
            return src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32;
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == src0->type;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16;
        case GGML_OP_POOL_2D_BACK:
            // the gradient is read as F32, the forward input only by MAX (as F32)
            return src0->type == GGML_TYPE_F32 && (src1->type == GGML_TYPE_F32 || ggml_get_op_params_i32(op, 0) == GGML_OP_POOL_AVG);
        case GGML_OP_GET_REL_POS:
            // the result is F16, the values are copied without conversion
            return src0->type == GGML_TYPE_F16;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        default:
            return true;
    }
}

static bool ggml_backend_cpu_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft) || ggml_backend_cpu_is_extra_buffer_type(buft);
    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_cpu_device_i = {
    /* .get_name             = */ ggml_backend_cpu_device_get_name,
    /* .get_description      = */ ggml_backend_cpu_device_get_description,
    /* .get_memory           = */ ggml_backend_cpu_device_get_memory,
    /* .get_type             = */ ggml_backend_cpu_device_get_type,
    /* .get_props            = */ ggml_backend_cpu_device_get_props,
    /* .init_backend         = */ ggml_backend_cpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_cpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_cpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_cpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_cpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// CPU backend - backend (reg)

static const char * ggml_backend_cpu_reg_get_name(ggml_backend_reg_t reg) {
    return "CPU";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_cpu_reg_get_device_count(ggml_backend_reg_t reg) {
    return 1;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_cpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_cpu_device_context ctx;
    static ggml_backend_device ggml_backend_cpu_device = {
        /* .iface   = */ ggml_backend_cpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ &ctx,
    };

    return &ggml_backend_cpu_device;
}

// This is intended to replace the the ggml_cpu_has_* functions when loading the CPU backend dynamically,
// and additionally to allow other backends to expose their own list of features that applications can query using the same API
static ggml_backend_feature * ggml_backend_cpu_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        ggml_cpu_init();

        std::vector<ggml_backend_feature> features;
        if (ggml_cpu_has_sse3()) {
            features.push_back({ "SSE3", "1" });
        }
        if (ggml_cpu_has_ssse3()) {
            features.push_back({ "SSSE3", "1" });
        }
        if (ggml_cpu_has_avx()) {
            features.push_back({ "AVX", "1" });
        }
        if (ggml_cpu_has_avx_vnni()) {
            features.push_back({ "AVX_VNNI", "1" });
        }
        if (ggml_cpu_has_avx2()) {
            features.push_back({ "AVX2", "1" });
        }
        if (ggml_cpu_has_f16c()) {
            features.push_back({ "F16C", "1" });
        }
        if (ggml_cpu_has_fma()) {
            features.push_back({ "FMA", "1" });
        }
        if (ggml_cpu_has_bmi2()) {
            features.push_back({ "BMI2", "1" });
        }
        if (ggml_cpu_has_avx512()) {
            features.push_back({ "AVX512", "1" });
        }
        if (ggml_cpu_has_avx512_vbmi()) {
            features.push_back({ "AVX512_VBMI", "1" });
        }
        if (ggml_cpu_has_avx512_vnni()) {
            features.push_back({ "AVX512_VNNI", "1" });
        }
        if (ggml_cpu_has_avx512_bf16()) {
            features.push_back({ "AVX512_BF16", "1" });
        }
        if (ggml_cpu_has_amx_int8()) {
            features.push_back({ "AMX_INT8", "1" });
        }
        if (ggml_cpu_has_neon()) {
            features.push_back({ "NEON", "1" });
        }
        if (ggml_cpu_has_arm_fma()) {
            features.push_back({ "ARM_FMA", "1" });
        }
        if (ggml_cpu_has_fp16_va()) {
            features.push_back({ "FP16_VA", "1" });
        }
        if (ggml_cpu_has_matmul_int8()) {
            features.push_back({ "MATMUL_INT8", "1" });
        }
        if (ggml_cpu_has_sve()) {
            features.push_back({ "SVE", "1" });
        }
        if (ggml_cpu_has_dotprod()) {
            features.push_back({ "DOTPROD", "1" });
        }
        if (ggml_cpu_get_sve_cnt() > 0) {
            static std::string sve_cnt = std::to_string(ggml_cpu_get_sve_cnt());
            features.push_back({ "SVE_CNT", sve_cnt.c_str() });
        }
        if (ggml_cpu_has_sme()) {
            features.push_back({ "SME", "1" });
        }
        if (ggml_cpu_has_sme2()) {
            features.push_back({ "SME2", "1" });
        }
        if (ggml_cpu_has_riscv_v()) {
            features.push_back({ "RISCV_V", "1" });
        }
        if (ggml_cpu_get_rvv_vlen() > 0) {
            static std::string rvv_vlen = std::to_string(ggml_cpu_get_rvv_vlen());
            features.push_back({ "RVV_VLEN", rvv_vlen.c_str() });
        }
        if (ggml_cpu_has_vsx()) {
            features.push_back({ "VSX", "1" });
        }
        if (ggml_cpu_has_vxe()) {
            features.push_back({ "VXE", "1" });
        }
        if (ggml_cpu_has_wasm_simd()) {
            features.push_back({ "WASM_SIMD", "1" });
        }
        if (ggml_cpu_has_llamafile()) {
            features.push_back({ "LLAMAFILE", "1" });
        }
    #ifdef GGML_USE_ACCELERATE
        features.push_back({ "ACCELERATE", "1" });
    #endif
    #ifdef GGML_USE_CPU_HBM
        features.push_back({ "CPU_HBM", "1" });
    #endif
    #ifdef GGML_USE_OPENMP
        features.push_back({ "OPENMP", "1" });
    #endif
    #ifdef GGML_USE_CPU_KLEIDIAI
        features.push_back({ "KLEIDIAI", "1" });
    #endif
    #ifdef GGML_USE_CPU_REPACK
        features.push_back({ "REPACK", "1" });
    #endif

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cpu_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_cpu_kvarn_store_direct_v1") == 0) {
        return (void *) +[](ggml_tensor * store) {
            if (!store || store->op != GGML_OP_KVARN_STORE ||
                    !store->src[0] || !store->src[1] || !store->src[2] || !store->src[3] ||
                    !store->src[0]->data || !store->src[1]->data ||
                    !store->src[2]->data || !store->src[3]->data) return false;
            // This store has no worker barriers or scratch allocation. Keeping
            // its implementation here makes CPU and RPC-produced records use
            // exactly the same transform, balancing and rounding operations.
            const ggml_compute_params params {0, 1, 0, nullptr, nullptr, true};
            ggml_compute_forward_kvarn_store(&params, store);
            return true;
        };
    }
    if (strcmp(name, "ggml_backend_kvarn_capabilities") == 0) {
        return (void *) +[](ggml_backend_dev_t, ggml_backend_kvarn_capabilities * result) {
            if (result == nullptr || result->struct_size < sizeof(*result) ||
                    result->abi_version != GGML_BACKEND_KVARN_CAPABILITIES_ABI_VERSION) {
                return false;
            }
            *result = {
                /* .struct_size                      = */ sizeof(*result),
                /* .abi_version                      = */ GGML_BACKEND_KVARN_CAPABILITIES_ABI_VERSION,
                /* .route_families                   = */ GGML_BACKEND_KVARN_ROUTE_PORTABLE_NATIVE,
                /* .supported_head_dims              = */ GGML_BACKEND_KVARN_HEAD_DIM_64 |
                                                          GGML_BACKEND_KVARN_HEAD_DIM_128 |
                                                          GGML_BACKEND_KVARN_HEAD_DIM_256 |
                                                          GGML_BACKEND_KVARN_HEAD_DIM_512,
                /* .store_materialize                = */ 1,
                /* .portable_direct_body             = */ 1,
                /* .portable_integrated_tail_f16     = */ 1,
                /* .portable_integrated_tail_bf16    = */ 1,
                /* .specialized_generic_mma          = */ 0,
                /* .specialized_decode_split         = */ 0,
                /* .specialized_decode_vector        = */ 0,
                /* .original_v_domain                = */ 0,
                /* .rotated_query_max_portable       = */ UINT32_MAX,
                /* .rotated_query_max_specialized    = */ 0,
                /* .physical_warp_size               = */ 1,
                /* .reserved                         = */ 0,
                /* .minimum_dynamic_shared_bytes     = */ 0,
            };
            return true;
        };
    }
    if (strcmp(name, "ggml_backend_kvarn_ops") == 0) {
        return (void *) +[](ggml_backend_dev_t) { return true; };
    }
    if (strcmp(name, "ggml_backend_kvarn_native_ops") == 0) {
        return (void *) +[](ggml_backend_dev_t) { return true; };
    }
    if (strcmp(name, "ggml_backend_kvarn_native_rotated_max_query_tokens") == 0) {
        return (void *) +[](ggml_backend_dev_t) { return UINT32_MAX; };
    }
    if (strcmp(name, "ggml_backend_kvarn_tail_attention_supported") == 0) {
        return (void *) +[](ggml_backend_dev_t,
                            ggml_type body_k, ggml_type body_v,
                            ggml_type tail_k, ggml_type tail_v,
                            int64_t d_k, int64_t d_v) {
            const bool body_ok = body_k == GGML_TYPE_F16 && body_v == GGML_TYPE_F16;
            const bool tail_ok =
                (tail_k == GGML_TYPE_F16 || tail_k == GGML_TYPE_BF16) &&
                (tail_v == GGML_TYPE_F16 || tail_v == GGML_TYPE_BF16);
            const bool dims_ok = d_k == d_v &&
                (d_k == 64 || d_k == 128 || d_k == 256 || d_k == 512);
            return body_ok && tail_ok && dims_ok;
        };
    }
    if (strcmp(name, "ggml_backend_kv_tail_attention_supported") == 0 ||
            strcmp(name, "ggml_backend_kv_tail_segmented_attention_supported") == 0) {
        return (void *) +[](ggml_type body_k, ggml_type body_v,
                            ggml_type tail_k, ggml_type tail_v,
                            int64_t d_k, int64_t d_v) {
            const auto row_convertible = [](ggml_type type) {
                return type == GGML_TYPE_F32 || ggml_get_type_traits(type)->to_float != nullptr;
            };
            // The CPU attached-tail reference consumes body rows through the
            // ordinary type-trait converter, including standard quantized KV
            // formats. Advertising only F16 forced an enormous
            // [sources,queries] graph gather despite the direct path already
            // supporting the stored body representation.
            const bool body_ok = row_convertible(body_k) && row_convertible(body_v);
            const bool tail_ok =
                (tail_k == GGML_TYPE_F16 || tail_k == GGML_TYPE_BF16) &&
                (tail_v == GGML_TYPE_F16 || tail_v == GGML_TYPE_BF16);
            const bool dims_ok = d_k == d_v &&
                (d_k == 64 || d_k == 128 || d_k == 256 || d_k == 512);
            return body_ok && tail_ok && dims_ok;
        };
    }
    if (strcmp(name, "ggml_backend_set_n_threads") == 0) {
        ggml_backend_set_n_threads_t fct = ggml_backend_cpu_set_n_threads;
        return (void *)fct;
    }
    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        ggml_backend_dev_get_extra_bufts_t fct = ggml_backend_cpu_device_get_extra_buffers_type;
        return (void *)fct;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cpu_get_features;
    }
    if (strcmp(name, "ggml_backend_set_abort_callback") == 0) {
        return (void *)ggml_backend_cpu_set_abort_callback;
    }
    if (strcmp(name, "ggml_backend_cpu_numa_init") == 0) {
        return (void *)ggml_numa_init;
    }
    if (strcmp(name, "ggml_backend_cpu_is_numa") == 0) {
        return (void *)ggml_is_numa;
    }
    if (strcmp(name, "ggml_backend_cpu_set_use_ref") == 0) {
        return (void *)ggml_backend_cpu_set_use_ref;
    }

    // threadpool - TODO:  move to ggml-base
    if (strcmp(name, "ggml_threadpool_new") == 0) {
        return (void *)ggml_threadpool_new;
    }
    if (strcmp(name, "ggml_threadpool_free") == 0) {
        return (void *)ggml_threadpool_free;
    }
    if (strcmp(name, "ggml_threadpool_pause") == 0) {
        return (void *)ggml_threadpool_pause;
    }
    if (strcmp(name, "ggml_backend_cpu_set_threadpool") == 0) {
        return (void *)ggml_backend_cpu_set_threadpool;
    }

    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_cpu_reg_i = {
    /* .get_name         = */ ggml_backend_cpu_reg_get_name,
    /* .get_device_count = */ ggml_backend_cpu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_cpu_reg_get_device,
    /* .get_proc_address = */ ggml_backend_cpu_get_proc_address,
};

ggml_backend_reg_t ggml_backend_cpu_reg(void) {
    // init CPU feature detection
    ggml_cpu_init();

    static struct ggml_backend_reg ggml_backend_cpu_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_cpu_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_cpu_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cpu_reg)
