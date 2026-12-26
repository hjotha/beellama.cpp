#include "llama-model-loader.h"

#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-hparams.h"
#include "llama-sinq.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <future>
#include <mutex>
#include <regex>
#include <unordered_set>

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_PQ2_0: name = LLAMA_FTYPE_PREFIX "PQ2_0 - 2.13 bpw (group 128)"; break;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0: name = LLAMA_FTYPE_PREFIX "PTQ1_0 - 1.75 bpw ternary (group 128)"; break;
        // ggufs packed before the Q2_0_G128 -> PQ2_0 rename carry the old ftype value.
        // They load and compute correctly; name it so it does not report as unknown.
        case LLAMA_FTYPE_MOSTLY_PQ2_0_LEGACY: name = LLAMA_FTYPE_PREFIX "PQ2_0 - 2.13 bpw (group 128, legacy ftype)"; break;
        case LLAMA_FTYPE_MOSTLY_F8_E4M3:   name = LLAMA_FTYPE_PREFIX "F8_E4M3"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(path.size() + 1, 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int idx = 0; idx < n_split; ++idx) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(llm_kv(kid), result, required);
    }

    // Named Prism metadata is read directly from llama-model.cpp, without the enum wrappers.
    template bool llama_model_loader::get_arr<std::string>(const std::string & key, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<int32_t>(const std::string & key, std::vector<int32_t> & result, bool required);

    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, 3>>(enum llm_kv kid, std::array<float, 3> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint64_t>>(enum llm_kv kid, std::vector<uint64_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (const std::string & key, bool & result,        bool required);
    template bool llama_model_loader::get_key<uint32_t>   (const std::string & key, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<std::string>(const std::string & key, std::string & result, bool required);

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<int32_t>    (enum llm_kv kid, int32_t & result,     bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != arr_info.length) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = llm_kv(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);


// the parameters of a tensor: an EXL3 trellis [16*K, n/16, k/16] holds the k x n weights of a linear, its scale vectors hold none
static int64_t llama_tensor_n_params(const ggml_tensor * t) {
    const std::string name = ggml_get_name(t);
    auto ends_with = [&](const char * suffix) {
        const size_t n = strlen(suffix);
        return name.size() > n && name.compare(name.size() - n, n, suffix) == 0;
    };
    if (ends_with(".exl3_trellis")) {
        return t->ne[1]*16 * t->ne[2]*16 * t->ne[3];
    }
    if (ends_with(".exl3_suh") || ends_with(".exl3_svh")) {
        return 0;
    }
    return ggml_nelements(t);
}

llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        bool is_streaming,
        const llama_model_stream_source_desc * stream_source,
        bool keep_host_pinned)
        : is_streaming(is_streaming), metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    this->keep_host_pinned = keep_host_pinned;
    this->lazy.streaming = is_streaming;
    auto register_gguf_weights = [&](const llama_file * f, uint16_t sid, const struct gguf_context * gctx, ggml_context * ctx) {
        const size_t expected_size =
            (stream_source && stream_source->file_sizes && sid < stream_source->n_files)
                ? stream_source->file_sizes[sid]
                : 0;
        if (stream_min_file_sizes.size() <= sid) {
            stream_min_file_sizes.resize(sid + 1, 0);
        }
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += llama_tensor_n_params(cur);
            n_bytes    += ggml_nbytes(cur);
            llama_tensor_weight w(f, sid, gctx, cur, expected_size, is_streaming);
            stream_min_file_sizes[sid] = std::max(stream_min_file_sizes[sid], w.offs + ggml_nbytes(cur));
            weights_map.emplace(std::move(tensor_name), std::move(w));
        }
    };
    auto validate_sinq_metadata = [](const gguf_context * metadata) {
        for (int64_t i = 0; i < gguf_get_n_kv(metadata); ++i) {
            const std::string key = gguf_get_key(metadata,i);
            if (key.find("beellama.qk_sinq.") == 0 && !llama_sinq_supported_metadata_key(key)) {
                throw std::runtime_error("unsupported SINQ metadata: " + key);
            }
        }
    };
    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            const std::string key = p->key;
            if (key.find("beellama.qk_sinq.") == 0 && !llama_sinq_supported_metadata_key(key)) {
                throw std::runtime_error("unsupported SINQ metadata: " + key);
            }
            kv_overrides.insert({key, *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;

    if (is_streaming) {
        load_mode = LLAMA_LOAD_MODE_NONE;
    }
    this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO;
    this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;

    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        file_data_offsets.push_back(gguf_get_data_offset(metadata));
        contexts.emplace_back(ctx);

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        register_gguf_weights(files.back().get(), 0, metadata, ctx);
        auto paths = splits;
        uint16_t n_split = 0;
        size_t n_backbone = 1;
        const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        if (n_split > 1) {
            uint16_t idx = 0;
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> prefix(fname.size() + 1, 0);
            if (paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)) {
                auto backbone = llama_get_list_splits(fname, idx, n_split);
                auto file_name = [](const std::string & path) {
                    return path.substr(path.find_last_of("/\\") + 1);
                };
                std::vector<std::string> extras;
                for (const auto & path : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return file_name(b) == file_name(path);
                    });
                    if (it != backbone.end()) {
                        *it = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.push_back(path);
                    }
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // special case for PLE-only GGUFs: no need to follow the exact split numbering (allow flexibility)
        // ref: https://github.com/ggml-org/llama.cpp/pull/31185
        auto is_ple_only = [](const gguf_context * ctx) {
            return gguf_get_n_tensors(ctx) == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), "per_layer_token_embd.weight") == 0;
        };
        bool skip_shard_order_validation = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            struct gguf_init_params probe_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ nullptr,
            };
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), probe_params) };
            skip_shard_order_validation |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        size_t n_backbone_files = 1;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            if (skip_shard_order_validation && idx < n_backbone) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                fclose(f);
            }
            ctx = nullptr; // still owned by contexts, not set by gguf on failure
            struct gguf_init_params split_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &ctx,
            };
            gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
            ggml_context_ptr ctx_ptr(ctx);
            if (!ctx_gguf) {
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }

            bool allow_override_tensor = false;
            if (idx < n_backbone) {
                const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                if (kid < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                if (idx_gguf != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", idx_gguf, fname_split, idx));
                }
                if (skip_shard_order_validation && is_ple_only(ctx_gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(ctx_gguf.get());
            } else {
                // an external PLE table replaces the one in the model, if any
                allow_override_tensor = is_ple_only(ctx_gguf.get());
                const bool numbered = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_COUNT).c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    numbered ? " (declared split numbering ignored)" : "");
            }

            validate_sinq_metadata(ctx_gguf.get());
            files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
            file_data_offsets.push_back(gguf_get_data_offset(ctx_gguf.get()));
            contexts.emplace_back(std::move(ctx_ptr));
            if (idx < n_backbone) {
                n_backbone_files = files.size();
            }

            // skipped splits are not in files, so idx != file index
            const uint16_t file_idx = files.size() - 1;
            const size_t expected_size =
                (stream_source && stream_source->file_sizes && file_idx < stream_source->n_files)
                    ? stream_source->file_sizes[file_idx]
                    : 0;
            if (stream_min_file_sizes.size() <= file_idx) {
                stream_min_file_sizes.resize(file_idx + 1, 0);
            }
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                const std::string tensor_name = cur->name;
                auto it = weights_map.find(tensor_name);
                if (it != weights_map.end()) {
                    // only override tensors of the model, not of another extra shard
                    if (!allow_override_tensor || it->second.idx >= n_backbone_files) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", __func__, tensor_name.c_str(), fname_split);
                    n_elements -= llama_tensor_n_params(it->second.tensor);
                    n_bytes    -= ggml_nbytes(it->second.tensor);
                    weights_map.erase(it);
                }
                n_elements += llama_tensor_n_params(cur);
                n_bytes    += ggml_nbytes(cur);
                llama_tensor_weight w(files.back().get(), file_idx, ctx_gguf.get(), cur, expected_size, is_streaming);
                stream_min_file_sizes[file_idx] = std::max(stream_min_file_sizes[file_idx], w.offs + ggml_nbytes(cur));
                weights_map.emplace(tensor_name, std::move(w));
            }
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            int declared_tensors = 0;
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            int declared_tensors = gguf_get_n_tensors(metadata);
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors, n_split > 1 && !has_extras);
            if (declared_tensors != (int) weights_map.size()) {
                if (n_split > 1 && !has_extras) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                }
                LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }

        // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too
        const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0) {
            throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                __func__, gguf_get_data_offset(metadata), tensor_align));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        file_data_offsets.push_back(gguf_get_data_offset(metadata));
        contexts.emplace_back(ctx);

        // Save tensors data offset info of the main file.
        register_gguf_weights(files.back().get(), 0, metadata, ctx);
    } else {
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        get_key("llama.tensor_set_complete", tensor_set_complete, false);
        const int64_t n_meta = gguf_get_n_tensors(metadata);
        if (tensor_set_complete) {
            for (int64_t i = 0; i < n_meta; i++) {
                const int64_t * ne = gguf_get_tensor_ne(metadata, i);
                if (ne[0] <= 0 || ne[1] <= 0 || ne[2] <= 0 || ne[3] <= 0) {
                    throw std::runtime_error(format("%s: tensor '%s' in the complete tensor set has no shape", __func__, gguf_get_tensor_name(metadata, i)));
                }
            }
            ggml_init_params params = { ggml_tensor_overhead()*(size_t) n_meta, NULL, true };
            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("%s: failed to create ggml context for tensor set", __func__));
            }
            contexts.emplace_back(ctx);
            for (int64_t i = 0; i < n_meta; i++) {
                ggml_tensor * cur = ggml_new_tensor(ctx, gguf_get_tensor_type(metadata, i), GGML_MAX_DIMS, gguf_get_tensor_ne(metadata, i));
                ggml_set_name(cur, gguf_get_tensor_name(metadata, i));
                if (weights_map.find(cur->name) != weights_map.end()) {
                    throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                }
                n_elements += llama_tensor_n_params(cur);
                n_bytes    += ggml_nbytes(cur);
                weights_map.emplace(cur->name, llama_tensor_weight(nullptr, 0, metadata, cur));
            }
        }
    }

    validate_sinq_metadata(metadata);
    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            case GGML_TYPE_PQ2_0: ftype = LLAMA_FTYPE_MOSTLY_PQ2_0; break;
            case GGML_TYPE_PTQ1_0: ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0; break;
            case GGML_TYPE_F8_E4M3: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3; break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                if (ftype_val == 43 || ftype_val == 44) {
                    throw std::runtime_error(
                        "legacy Bee TQ3/TQ4 weight format was removed in v0.4.0; re-quantize the model from source");
                }
                ftype = (llama_ftype) ftype_val;
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            const size_t MAX_VALUE_LEN = 40;
            std::string value          = gguf_kv_to_str(metadata, i, MAX_VALUE_LEN);
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (this->use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        this->use_mmap = false;
    }

    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, const ggml_tensor * scale_meta, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_SET_ROWS:
            {
                // w holds the row indices (e.g. d2t)
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                op_tensor = ggml_set_rows(ctx, a, b, w);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], 512, w->ne[2], w->ne[3]);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_ext(ctx, w, b, s, nullptr);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                // Used for either MoE expert routing or embedded adapter routing
                const int n_ids_used = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
                GGML_ASSERT(n_ids_used > 0);
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_ids_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_id_ext(ctx, w, b, ids, s, nullptr);
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used_max();
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        case GGML_OP_EXL3_MUL_MAT:
            {
                // w is the trellis; the scales go to the same buffer type
                const int64_t k = w->ne[2]*16;
                ggml_tensor * suh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, k);
                ggml_tensor * svh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, w->ne[1]*16);
                ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 512);
                op_tensor = ggml_exl3_mul_mat(ctx, w, b, suh, svh, hparams.exl3_codebook);
            } break;
        case GGML_OP_EXL3_MUL_MAT_ID:
            {
                // w is the stack of expert trellises, as for GGML_OP_MUL_MAT_ID
                const int64_t k        = w->ne[2]*16;
                const int64_t n_expert = w->ne[3];
                const int64_t n_used   = std::min<int64_t>(n_expert, 2);
                ggml_tensor * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n_expert);
                ggml_tensor * svh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, w->ne[1]*16, n_expert);
                ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 512);
                op_tensor = ggml_exl3_mul_mat_id(ctx, w, b, ids, suh, svh, hparams.exl3_codebook);
            } break;
        case GGML_OP_EXL3_GET_ROWS:
            {
                // w is the row table of the token embedding; its signs go to the same buffer type
                const int64_t groups = (hparams.n_embd + 255)/256;
                ggml_tensor * signs = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, groups);
                ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_exl3_get_rows(ctx, w, ids, signs, hparams.n_embd);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// find the first buffer type in the list that can use the tensor
static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, const ggml_tensor * scale_meta, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (weight_buft_supported(hparams, tensor, scale_meta, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

// A GPU's staging buffer can hold CPU weights. Metal shared and mapped buffers
// report device ownership and remain on the GPU side of this distinction.
static ggml_backend_dev_t sinq_placement_device(ggml_backend_buffer_type_t buft, const buft_list_t & cpu_bufts) {
    auto * dev = ggml_backend_buft_get_device(buft);
    // All-CPU Meta buffers are host buffers too, but still own distinct shards.
    if (ggml_backend_dev_is_meta(dev)) {
        return dev;
    }
    if (ggml_backend_buft_is_host(buft)) {
        return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (dev) {
        return dev;
    }
    for (const auto & [candidate, type] : cpu_bufts) {
        if (type == buft && ggml_backend_dev_type(candidate) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return candidate;
        }
    }
    return nullptr;
}

static bool sinq_device_supported(ggml_backend_dev_t dev) {
    if (!dev) {
        return false;
    }
    if (ggml_backend_dev_is_meta(dev)) {
        const size_t count = ggml_backend_meta_device_count(dev);
        for (size_t i = 0; i < count; ++i) {
            if (!sinq_device_supported(ggml_backend_meta_device_get(dev, i))) {
                return false;
            }
        }
        return count > 0;
    }
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return true;
    }
    const auto reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return false;
    }
    const char * name = ggml_backend_reg_name(reg);
    return strcmp(name, "CUDA") == 0 || strcmp(name, "ROCm") == 0 ||
           strcmp(name, "Vulkan") == 0 || strcmp(name, "MTL") == 0;
}

static bool sinq_scale_buft_supported(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, int64_t n_channels) {
    if (!ggml_backend_dev_supports_buft(dev, buft)) {
        return false;
    }
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 5, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("failed to create SINQ placement probe context");
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(buft, 0));
    if (!buffer) {
        return false;
    }
    auto * scale = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_channels);
    scale->buffer = buffer.get();
    for (const int n_tokens : {1, 512}) {
        auto * activations = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_channels, n_tokens);
        if (!ggml_backend_dev_supports_op(dev, ggml_mul(ctx.get(), activations, scale))) {
            return false;
        }
    }
    return true;
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

bool llama_model_loader::lazy_read::add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w) {
    if (streaming || mode == LLAMA_LAZY_MODE_OFF) {
        return false;
    }

    // do not lazy-read small tensors, it has significant overhead and is not worth it
    constexpr size_t auto_min_size = 4ull * 1024 * 1024 * 1024;
    if (mode != LLAMA_LAZY_MODE_ON && ggml_nbytes(t) <= auto_min_size) {
        return false;
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not available, so tensor %s (size = %zu MiB) is loaded into RAM in full\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
        return false;
    }

    if (w) {
        ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        tensors.insert(name);

        LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
    }

    return true;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // set below, before buft_for_tensor() runs
    bool is_lazy = false;
    bool use_cpu_host_buft = false;
    // the op of an EXL3 tensor, for the buffer type probe (GGML_OP_NONE otherwise)
    ggml_op exl3_op = GGML_OP_NONE;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy, mtp_layer_begin >= 0 && tn.bid >= mtp_layer_begin };

        auto it = ctx_map.find(key);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            if (files.empty()) {
                max_n_tensors += hparams.n_layer()*256; // this should be well above what any model actually uses
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(key, ctx);

            return ctx;
        }
        return it->second.get();
    };

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            const size_t nbytes = ggml_nbytes(t_meta);
            LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", tn.str().c_str(), nbytes);

            size_data -= nbytes;
            n_created++;

            // Qwen35's generic scale pass only visits loaded weights. Account for
            // sidecars of an explicitly skipped MTP weight without allocating them.
            if (!load_mtp && hparams.n_layer_nextn > 0 && get_arch() == LLM_ARCH_QWEN35 &&
                    (flags & TENSOR_SKIP) && tn.bid >= static_cast<int>(hparams.n_layer()) &&
                    tn.suffix && strcmp(tn.suffix, "weight") == 0) {
                for (const char * suffix : { "scale", "input_scale" }) {
                    const auto name = LLM_TN_IMPL(get_arch(), tn.tensor, suffix, tn.bid, tn.xid).str();
                    if (const auto * sidecar = get_tensor_meta(name.c_str())) {
                        size_data -= ggml_nbytes(sidecar);
                        ++n_created;
                        LLAMA_LOG_DEBUG("%s: ignoring sidecar %s of skipped MTP weight\n", __func__, name.c_str());
                    }
                }
            }

            return nullptr;
        }

        const bool is_matmul = info.op == GGML_OP_MUL_MAT || info.op == GGML_OP_MUL_MAT_ID;
        const bool is_matmul_weight = is_matmul && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0 && !(flags & TENSOR_NO_SCALE);
        const bool is_matmul_scale  = is_matmul && tn.suffix != nullptr &&
            (strcmp(tn.suffix, "scale") == 0 || strcmp(tn.suffix, "input_scale") == 0);

        if ((flags & TENSOR_NO_SCALE) && ggml_needs_scale(t_meta->type)) {
            throw std::runtime_error(format("tensor '%s' takes no weight scale, so type %s is not supported; re-convert the model",
                tn.str().c_str(), ggml_type_name(t_meta->type)));
        }

        // the scale is a source of the matmul, so it goes where the weight is
        if (is_matmul_scale) {
            const auto it = matmul_weight_bufts.find(LLM_TN_IMPL(tn.arch, tn.tensor, "weight", tn.bid, tn.xid).str());
            if (it != matmul_weight_bufts.end()) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(it->second);
                // CPU extra buffers (repack, AMX, KleidiAI) only hold the layouts of their weights
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(it->second)) {
                    return ggml_backend_dev_buffer_type(dev);
                }
                return it->second;
            }
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors are always used with GGML_OP_MUL_MAT_ID
        ggml_op op;
        const bool sinq_scale = tn.suffix != nullptr && strcmp(tn.suffix, "weight.sinq_scale2") == 0;
        if (exl3_op != GGML_OP_NONE) {
            op = exl3_op;
        } else if (tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0) {
            op = info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD;
        } else if (is_matmul_scale) {
            // scale without a weight
            op = GGML_OP_MUL;
        } else if (hparams.router_layer >= 0 && tn.suffix != nullptr &&
                (strcmp(tn.suffix, "lora_a") == 0 || strcmp(tn.suffix, "lora_b") == 0)) {
            op = GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        const ggml_tensor * scale_meta = nullptr;
        ggml_tensor user_scale_meta = {};
        if (is_matmul_weight && (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID)) {
            const std::string scale_name = LLM_TN_IMPL(tn.arch, tn.tensor, "scale", tn.bid, tn.xid).str();
            scale_meta = get_tensor_meta(scale_name.c_str());
            if (!scale_meta && files.empty()) {
                const int64_t tid = gguf_find_tensor(metadata, scale_name.c_str());
                if (tid != -1) {
                    user_scale_meta.type = gguf_get_tensor_type(metadata, tid);
                    memcpy(user_scale_meta.ne, gguf_get_tensor_ne(metadata, tid), sizeof(user_scale_meta.ne));
                    scale_meta = &user_scale_meta;
                }
            }
            if (!scale_meta && ggml_needs_scale(t_meta->type)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing; re-convert the model",
                    tn.str().c_str(), ggml_type_name(t_meta->type), scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[1])) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar or have one value per output channel", scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT_ID && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[2]) &&
                    !(scale_meta->ne[0] == t_meta->ne[1] && scale_meta->ne[1] == t_meta->ne[2] && scale_meta->ne[2] == 1 && scale_meta->ne[3] == 1)) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar, per expert or per output channel and expert", scale_name.c_str()));
            }
        }

        if (use_cpu_host_buft) {
            if (is_matmul_weight) {
                matmul_weight_bufts[tn.str()] = lazy_read::buft();
            }
            return lazy_read::buft();
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                buft_list = buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_buffer_type_t buft = nullptr;

        auto find_override = [&](const std::string & name) -> ggml_backend_buffer_type_t {
            for (const auto * override = tensor_buft_overrides; override && override->pattern; ++override) {
                if (std::regex_search(name, std::regex(override->pattern))) {
                    return override->buft;
                }
            }
            return nullptr;
        };
        const auto override_buft = tensor_buft_overrides ? find_override(tn.str()) : nullptr;

        if (sinq_scale) {
            const std::string base_name = LLM_TN_IMPL(tn.arch, tn.tensor, "weight", tn.bid, tn.xid).str();
            const auto it = matmul_weight_bufts.find(base_name);
            if (it == matmul_weight_bufts.end()) {
                throw std::runtime_error(format("QK SINQ cannot resolve the base placement for '%s'", t_meta->name));
            }
            const auto base_buft = it->second;
            const auto base_dev = sinq_placement_device(base_buft, *buft_list_cpu);
            if (!sinq_device_supported(base_dev)) {
                throw std::runtime_error(format("QK SINQ base weight '%s' has unsupported placement '%s'",
                    base_name.c_str(), ggml_backend_buft_name(base_buft)));
            }

            // In automatic placement, follow any fallback selected for the
            // base matmul. Explicit placement changes must agree on the device.
            auto * requested_scale_buft = override_buft;
            if (find_override(base_name)) {
                auto base_meta = *require_tensor_meta(base_name);
                const auto base_scale_name = LLM_TN_IMPL(tn.arch, tn.tensor, "scale", tn.bid, tn.xid).str();
                const auto * base_scale_meta = get_tensor_meta(base_scale_name.c_str());
                if (!ggml_backend_dev_supports_buft(base_dev, base_buft) ||
                        !weight_buft_supported(hparams, &base_meta, base_scale_meta, GGML_OP_MUL_MAT, base_buft, base_dev)) {
                    throw std::runtime_error(format("QK SINQ base weight '%s' cannot use matmul on buffer '%s'",
                        base_name.c_str(), ggml_backend_buft_name(base_buft)));
                }
                if (!requested_scale_buft) {
                    requested_scale_buft = select_weight_buft(hparams, &base_meta, base_scale_meta, GGML_OP_MUL_MAT, buft_list);
                }
            }
            if (requested_scale_buft && sinq_placement_device(requested_scale_buft, *buft_list_cpu) != base_dev) {
                throw std::runtime_error(format("QK SINQ scale placement must match base weight '%s'; use matching tensor placement overrides",
                    base_name.c_str()));
            }

            // CPU repack and host staging buffers are for the matrix data.
            // The companion and its F32 cache use ordinary storage on its device.
            buft = ggml_backend_dev_buffer_type(base_dev);
            if (override_buft && ggml_backend_dev_type(base_dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                buft = override_buft;
            }
            if (!sinq_scale_buft_supported(base_dev, buft, t_meta->ne[0])) {
                throw std::runtime_error(format("QK SINQ companion '%s' cannot use F32 broadcast multiply on buffer '%s'",
                    t_meta->name, ggml_backend_buft_name(buft)));
            }
        } else if (override_buft) {
            if (override_buft == ggml_backend_cpu_buffer_type()) {
                // when overriding to a CPU buffer, consider the extra buffer types
                buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list_cpu);
                if (use_mmap) {
                    static std::once_flag once;
                    std::call_once(once, [] {
                        LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                    });
                }
            } else {
                buft = override_buft;
            }
        }

        if (override_buft) {
            LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                    t_meta->name, ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                    buft ? ggml_backend_buft_name(buft) : "unavailable");
        }
        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        // avoid using a host buffer when using mmap, unless the caller asked to keep the
        // matched tensors page-locked (e.g. host-resident MoE experts read by the expert cache)
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        if (use_mmap && !keep_host_pinned && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("no CPU backend found");
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        if (is_matmul_weight) {
            matmul_weight_bufts[tn.str()] = buft;
        }

        return buft;
    };

    // a virtual model: no file and no tensor set, every tensor is made with the shape the model asks for
    if (files.empty() && !tensor_set_complete) {
        if (hparams.exl3_codebook >= 0) {
            throw std::runtime_error("EXL3 linears are only loaded from a model file or a complete tensor set");
        }
        if (flags & TENSOR_SKIP_IF_VIRTUAL) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        GGML_ASSERT(buft != nullptr);
        ggml_context * ctx = ctx_for_buft(buft);
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        return ret;
    }

    // EXL3 linear: "<name>.exl3_trellis/_suh/_svh" are in the file instead of "<name>.weight", the trellis stands for it
    // this runs before the caller sees a missing weight, so an optional head is not replaced by the tied embedding
    if (hparams.exl3_codebook >= 0 && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0) {
        const std::string name = tn.str();
        const std::string base = name.substr(0, name.size() - strlen(".weight"));
        const ggml_tensor * trellis = get_tensor_meta((base + ".exl3_trellis").c_str());
        if (trellis != nullptr) {
            const ggml_tensor * suh = get_tensor_meta((base + ".exl3_suh").c_str());
            const ggml_tensor * svh = get_tensor_meta((base + ".exl3_svh").c_str());
            // a linear {k, n}, or the experts of a MoE layer {k, n, E} stacked in one trellis with one suh/svh row each
            const bool    experts = ne.size() == 3;
            const int64_t k  = ne.size() >= 2 ? ne.begin()[0] : 0;
            const int64_t n  = ne.size() >= 2 ? ne.begin()[1] : 0;
            const int64_t ex = experts ? ne.begin()[2] : 1;
            const int64_t tw = trellis->ne[0];
            // 16*K int16 per 16x16 tile: K = 1..8, or 1.5, 2.5, 3.5 with mul1
            const bool rate_ok = (tw % 16 == 0 && tw >= 16 && tw <= 128) || (hparams.exl3_codebook == 2 && (tw == 24 || tw == 40 || tw == 56));
            if (get_tensor_meta(name.c_str()) != nullptr || suh == nullptr || svh == nullptr || k <= 0 || n <= 0 || ex <= 0 ||
                    ne.size() > 3 || k % 128 != 0 || n % 128 != 0 || trellis->type != GGML_TYPE_I16 || !rate_ok ||
                    trellis->ne[1]*16 != n || trellis->ne[2]*16 != k || trellis->ne[3] != ex ||
                    suh->type != GGML_TYPE_F16 || suh->ne[0] != k || ggml_nelements(suh) != k*ex ||
                    svh->type != GGML_TYPE_F16 || svh->ne[0] != n || ggml_nelements(svh) != n*ex) {
                throw std::runtime_error(format("%s: EXL3 linear '%s' does not match the weight %s",
                        __func__, base.c_str(), llama_format_tensor_shape(std::vector<int64_t>(ne)).c_str()));
            }
            if ((flags & (TENSOR_DUPLICATED | TENSOR_ALLOW_RESHAPE)) ||
                    llm_tensor_info_for(tn.tensor).op != (experts ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT)) {
                throw std::runtime_error(format("%s: EXL3 linear '%s' is not used as a plain matmul weight", __func__, base.c_str()));
            }

            ggml_tensor t_meta = *trellis;
            exl3_op = experts ? GGML_OP_EXL3_MUL_MAT_ID : GGML_OP_EXL3_MUL_MAT;
            ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
            exl3_op = GGML_OP_NONE;
            if (buft == nullptr) {
                // unused: buft_for_tensor counted the trellis
                size_data -= ggml_nbytes(suh) + ggml_nbytes(svh);
                n_created += 2;
                return nullptr;
            }

            ggml_context * ctx = ctx_for_buft(buft);
            ggml_tensor  * res = nullptr;
            for (const ggml_tensor * meta : { trellis, suh, svh }) {
                ggml_tensor * t = ggml_dup_tensor(ctx, meta);
                ggml_set_name(t, ggml_get_name(meta));
                res = res ? res : t;
            }
            n_created += 3;
            return res;
        }

        // EXL3 row-ring table (a quantized token embedding): "<name>.exl3r_trellis/_signs" instead of "<name>.weight"
        const ggml_tensor * table = get_tensor_meta((base + ".exl3r_trellis").c_str());

        // EXL3 n-gram row table (qwen4exp PLE): one ring of `width` per row and a bias per hash head in place of the signs.
        // The arch creates the bias ("<name>.exl3r_bias") and decodes the rows it gathers on the host, so the table stays
        // in host memory, read on demand when the arch marks it lazy
        if (table != nullptr && get_tensor_meta((base + ".exl3r_bias").c_str()) != nullptr) {
            const int64_t width  = ne.size() == 2 ? ne.begin()[0] : 0;
            const int64_t n_rows = ne.size() == 2 ? ne.begin()[1] : 0;
            const int64_t K      = width > 0 ? (table->ne[0] - 1)*16/width : 0;
            if (get_tensor_meta(name.c_str()) != nullptr || get_tensor_meta((base + ".exl3r_signs").c_str()) != nullptr ||
                    K < 1 || K > 8 || (width*K) % 16 != 0 || table->ne[0] != 1 + width*K/16 || table->type != GGML_TYPE_I16 ||
                    table->ne[1] != n_rows || table->ne[2] != 1 || table->ne[3] != 1) {
                throw std::runtime_error(format("%s: EXL3 n-gram row table '%s' does not match the weight %s",
                        __func__, base.c_str(), llama_format_tensor_shape(std::vector<int64_t>(ne)).c_str()));
            }
            if ((flags & (TENSOR_DUPLICATED | TENSOR_ALLOW_RESHAPE)) || llm_tensor_info_for(tn.tensor).op != GGML_OP_GET_ROWS) {
                throw std::runtime_error(format("%s: EXL3 n-gram row table '%s' is not used as an embedding table", __func__, base.c_str()));
            }
            if (flags & TENSOR_SKIP) {
                size_data -= ggml_nbytes(table);
                n_created++;
                return nullptr;
            }

            const std::string table_name = base + ".exl3r_trellis";
            if ((flags & TENSOR_READ_LAZY) && !files.empty() && !lazy.streaming) {
                is_lazy = lazy.add(table_name, table, no_alloc ? nullptr : &require_weight(table_name.c_str()));
            }
            ggml_tensor * res = ggml_dup_tensor(ctx_for_buft(lazy_read::buft()), table);
            ggml_set_name(res, ggml_get_name(table));
            n_created++;
            return res;
        }

        if (table != nullptr) {
            const ggml_tensor * signs = get_tensor_meta((base + ".exl3r_signs").c_str());
            const int64_t width  = ne.size() == 2 ? ne.begin()[0] : 0;
            const int64_t n_rows = ne.size() == 2 ? ne.begin()[1] : 0;
            // rows are padded to whole groups of 256, one ring of 1 + 16*K words each
            const int64_t groups = (width + 255)/256;
            const int64_t rw     = groups > 0 && table->ne[0] % groups == 0 ? table->ne[0]/groups - 1 : 0;
            if (get_tensor_meta(name.c_str()) != nullptr || signs == nullptr || width <= 0 || n_rows <= 0 ||
                    table->type != GGML_TYPE_I16 || table->ne[1] != n_rows || table->ne[2] != 1 || table->ne[3] != 1 ||
                    rw < 16 || rw > 128 || rw % 16 != 0 || signs->type != GGML_TYPE_F16 || signs->ne[0] != 256 ||
                    signs->ne[1] != groups || signs->ne[2] != 1 || signs->ne[3] != 1) {
                throw std::runtime_error(format("%s: EXL3 row table '%s' does not match the weight %s",
                        __func__, base.c_str(), llama_format_tensor_shape(std::vector<int64_t>(ne)).c_str()));
            }
            if (flags & TENSOR_DUPLICATED) {
                throw std::runtime_error(format("%s: EXL3 row table '%s' cannot be the tied output head", __func__, base.c_str()));
            }
            if ((flags & TENSOR_ALLOW_RESHAPE) || llm_tensor_info_for(tn.tensor).op != GGML_OP_GET_ROWS) {
                throw std::runtime_error(format("%s: EXL3 row table '%s' is not used as an embedding table", __func__, base.c_str()));
            }

            ggml_tensor t_meta = *table;
            exl3_op = GGML_OP_EXL3_GET_ROWS;
            ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
            exl3_op = GGML_OP_NONE;
            if (buft == nullptr) {
                size_data -= ggml_nbytes(signs);
                n_created += 1;
                return nullptr;
            }

            ggml_context * ctx = ctx_for_buft(buft);
            ggml_tensor  * res = ggml_dup_tensor(ctx, table);
            ggml_set_name(res, ggml_get_name(table));
            ggml_tensor  * sg  = ggml_dup_tensor(ctx, signs);
            ggml_set_name(sg, ggml_get_name(signs));
            n_created += 2;
            return res;
        }
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    if (flags & TENSOR_READ_LAZY) {
        if (lazy.streaming) {
            // Streamed temp files are sparse or transient (deleted in disk-mode=none), so never lazy-mmap them;
            // keep TENSOR_READ_LAZY tensors in writable CPU host RAM via lazy_read::buft() instead of GPU/CUDA_Host.
            if (lazy.mode == LLAMA_LAZY_MODE_ON) {
                static std::once_flag once;
                std::call_once(once, []() {
                    LLAMA_LOG_WARN("%s: lazy_mode=ON disk mmap is disabled during streaming; using writable CPU host RAM\n", __func__);
                });
            }
            use_cpu_host_buft = true;
        } else {
            // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
            is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()));
            use_cpu_host_buft = is_lazy;
        }
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (buft == nullptr) {
        return nullptr;
    }

    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    return tensor;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    std::unordered_set<std::string> created;
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            created.insert(ggml_get_name(t));
        }
    }
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            if (!ggml_needs_scale(t->type)) {
                continue;
            }
            std::string scale_name = ggml_get_name(t);
            if (scale_name.size() > 7 && scale_name.compare(scale_name.size() - 7, 7, ".weight") == 0) {
                scale_name.resize(scale_name.size() - 7);
            }
            scale_name += ".scale";
            if (!created.count(scale_name)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing or not used by this architecture; re-convert the model",
                    ggml_get_name(t), ggml_type_name(t->type), scale_name.c_str()));
            }
        }
    }

    if (n_created > n_tensors) {
        throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
    }
    if (n_created < n_tensors) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
        }
        LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    // note: read_lazy also requires mmap; this condition make sure it's usable even when --load-mode is not set to mmap
    if (use_mmap || lazy.any()) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    is_numa = is_numa_fn();
                }
            }

            const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;

            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch_size, is_numa,
                    lazy.for_file(idx));
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    // compute the total size of all tensors for progress reporting
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// merge a list of [first, last) ranges into a sorted, non-overlapping list
static mapping_ranges merge_ranges(mapping_ranges ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    mapping_ranges res;
    for (const auto & range : ranges) {
        if (!res.empty() && range.first <= res.back().last) {
            res.back().last = std::max(res.back().last, range.last);
        } else {
            res.push_back(range);
        }
    }

    return res;
}

// subtract the sorted, non-overlapping ranges 'sub' from 'a'
static mapping_ranges sub_ranges(const mapping_ranges & a, const mapping_ranges & sub) {
    mapping_ranges res;

    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.last <= cur || y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.push_back({ cur, y.first });
            }
            cur = std::max(cur, y.last);
        }
        if (cur < x.last) {
            res.push_back({ cur, x.last });
        }
    }

    return res;
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // data of this context, and data of the other contexts that share the same file
    // a weight that is mapped in several contexts (e.g. the token embedding) is not foreign data
    std::unordered_set<const llama_tensor_weight *> own;
    mapping_ranges own_ranges;
    mapping_ranges other;

    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx) {
            continue;
        }
        own.insert(weight);
        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
    }

    for (const auto & it : ctx_map) {
        if (!it.second || it.second.get() == ctx) {
            continue;
        }

        for (ggml_tensor * tensor = ggml_get_first_tensor(it.second.get()); tensor; tensor = ggml_get_next_tensor(it.second.get(), tensor)) {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx || own.count(weight)) {
                continue;
            }
            other.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    }

    return sub_ranges(merge_ranges(std::move(own_ranges)), merge_ranges(std::move(other)));
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (!use_mmap) { return; }
    mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;

    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs + offs, SEEK_SET);
        file->read_raw(buf, size);
    }

    if (check_tensors && !ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
    // NVMe raid configurations might require more / larger buffers.
    constexpr size_t n_buffers = 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency
    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1 * 1024 * 1024;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        if (use_mmap || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.empty() ? nullptr : bufs[0];
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs[0])),
            ggml_backend_name(upload_backend));
    }

    std::vector<ggml_tensor *> tensors;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        tensors.push_back(cur);
    }

    // without mmap, tensors in non-host buffers are staged through a temporary buffer sized like the tensor
    // load them biggest-first so the largest staging buffer is allocated while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
            const bool staged_b = b->buffer && !ggml_backend_buffer_is_host(b->buffer);
            if (staged_a != staged_b) {
                return staged_a;
            }
            return staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

    // staging buffer for non-host buffers without async uploads, reused because a fresh allocation per tensor page faults on every load
    // allocated from the CPU buffer type, which uses vm_allocate on Apple platforms, so freeing it returns its pages to the OS right away
    ggml_backend_buffer_ptr read_buf;
    for (struct ggml_tensor * cur : tensors) {
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            continue;
        }

        if (progress_callback) {
            if (!progress_callback((float) size_done / size_data, progress_callback_user_data)) {
                return false;
            }
        }

        size_t n_size = ggml_nbytes(cur);

        const bool from_mapping = use_mmap || lazy.has(cur);

        if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            // the tensors of a file can be spread across several buffers - find the one containing this tensor's data
            ggml_backend_buffer_t buf_mmap = nullptr;
            for (const auto & buf : bufs) {
                const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    break;
                }
            }

            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                    return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                }));
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);

                // locking a lazy tensor would fault all of it in, which is what lazy avoids
                if (lmlocks && !lazy.has(cur)) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    lmlock->grow_to(weight->offs + n_size);
                }

                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
        } else {
            const auto & file = files.at(weight->idx);

            // Even all-CPU Meta buffers expose virtual addresses, not a
            // contiguous host allocation. Scatter through tensor_set below.
            const auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(cur->buffer));
            if (ggml_backend_buffer_is_host(cur->buffer) && (!dev || !ggml_backend_dev_is_meta(dev))) {
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(buffer_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // with direct IO read the aligned range around the tensor and use the data inside it, so no bounce buffer is needed
                    const size_t align          = file->read_alignment();
                    const size_t aligned_offset = weight->offs & ~(align - 1);
                    const size_t pad            = weight->offs - aligned_offset;
                    const size_t read_size      = (pad + n_size + align - 1) & ~(align - 1);
                    const size_t buf_size       = read_size + align - 1;

                    // tensors come biggest-first: shrink the buffer when it gets too large, so peak memory stays close to one tensor
                    const size_t read_buf_size = read_buf ? ggml_backend_buffer_get_size(read_buf.get()) : 0;
                    if (!read_buf || read_buf_size < buf_size || read_buf_size > 2*buf_size) {
                        // free the old buffer first, so only one is alive
                        read_buf.reset();
                        read_buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), buf_size));
                        if (!read_buf) {
                            throw std::runtime_error(format("failed to allocate a %zu-byte staging buffer", buf_size));
                        }
                    }
                    uint8_t * read_dst = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(read_buf.get()), align);
                    file->seek(aligned_offset, SEEK_SET);
                    file->read_raw_unsafe(read_dst, read_size);

                    const uint8_t * data = read_dst + pad;
                    ggml_backend_tensor_set(cur, data, 0, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, data, n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        size_done += n_size;
    }

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

bool llama_model_loader::load_all_data_streaming(
        const std::vector<std::pair<struct ggml_context *, std::vector<ggml_backend_buffer_t>>> & ctx_bufs,
        llama_model_stream_loader_fn stream_fn,
        void * stream_user_data,
        const llama_model_stream_source_desc * stream_source,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data,
        uint32_t chunk_bytes) {
    const bool has_custom_source = stream_source != nullptr && stream_source->register_tensor != nullptr;
    if ((files.empty() && !has_custom_source) || !stream_fn) {
        return false;
    }

    const size_t n_files = has_custom_source ? stream_source->n_files : files.size();
    if (n_files == 0 || n_files > UINT16_MAX) {
        return false;
    }
    static constexpr int MAX_ASYNC_DEVS = 16;
    static constexpr int MAX_WORKERS    = 32;

    struct full_staging_state {
        std::mutex           mtx;
        std::vector<uint8_t> buf;
        std::atomic<size_t>  remaining{0};
        explicit full_staging_state(size_t n) : remaining(n) {}
    };

    struct tensor_target {
        size_t                               file_offs;
        size_t                               nbytes;     // source byte length in file
        size_t                               prefix_max_end;
        ggml_tensor *                        tensor;     // nullptr for verification-only extra targets
        size_t                               dst_offs;   // destination byte offset within tensor
        size_t                               dst_nbytes; // full tensor byte size (0 for verification-only)
        bool                                 is_host;
        bool                                 needs_full_staging;
        int                                  async_dev_idx;
        std::shared_ptr<full_staging_state>  full_stage;
        llama_model_stream_transform_fn      transform_fn;
        void *                               transform_ud;
    };

    std::vector<size_t> data_offsets(n_files, 0);
    std::vector<size_t> file_sizes(n_files, 0);
    for (size_t i = 0; i < n_files; ++i) {
        if (stream_source && stream_source->file_data_offsets && i < stream_source->n_files) {
            data_offsets[i] = stream_source->file_data_offsets[i];
        } else if (i < file_data_offsets.size()) {
            data_offsets[i] = file_data_offsets[i];
        }
        if (stream_source && stream_source->file_sizes && i < stream_source->n_files && stream_source->file_sizes[i] > 0) {
            file_sizes[i] = stream_source->file_sizes[i];
        } else if (i < files.size()) {
            const size_t min_sz = i < stream_min_file_sizes.size() ? stream_min_file_sizes[i] : 0;
            file_sizes[i] = std::max(files[i]->size(), min_sz);
        }
    }

    std::vector<std::vector<tensor_target>> targets_by_file(n_files);
    std::vector<ggml_backend_dev_t>         async_devs;
    ggml_backend_buffer_type_t              host_buft = nullptr;

    struct tensor_placement {
        bool is_host;
        bool needs_full_staging;
        int  async_dev_idx;
    };
    auto classify_tensor = [&](const ggml_tensor * cur) -> tensor_placement {
        auto * buft = cur->buffer ? ggml_backend_buffer_get_type(cur->buffer) : nullptr;
        const auto dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        const bool is_host = cur->buffer && ggml_backend_buffer_is_host(cur->buffer) &&
                             (!dev || !ggml_backend_dev_is_meta(dev));
        bool is_default_dev_buft = false;
        int  async_dev_idx       = -1;

        if (!is_host) {
            is_default_dev_buft = (dev != nullptr && buft == ggml_backend_dev_buffer_type(dev));
            if (is_default_dev_buft && !ggml_backend_dev_is_meta(dev)) {
                for (size_t di = 0; di < async_devs.size(); ++di) {
                    if (async_devs[di] == dev) {
                        async_dev_idx = static_cast<int>(di);
                        break;
                    }
                }
                if (async_dev_idx < 0 && static_cast<int>(async_devs.size()) < MAX_ASYNC_DEVS) {
                    ggml_backend_dev_props props;
                    ggml_backend_dev_get_props(dev, &props);
                    if (props.caps.async && props.caps.host_buffer && props.caps.events) {
                        if (auto * hbuft = ggml_backend_dev_host_buffer_type(dev)) {
                            if (!host_buft) {
                                host_buft = hbuft;
                            }
                            async_dev_idx = static_cast<int>(async_devs.size());
                            async_devs.push_back(dev);
                        }
                    }
                }
            }
        }
        // Repack/split/custom non-host buffer types require a single full-tensor set_tensor(0, nbytes) call.
        const bool needs_full_staging = !is_host && (!is_default_dev_buft || (dev && ggml_backend_dev_is_meta(dev)));
        return { is_host, needs_full_staging, async_dev_idx };
    };

    auto validate_and_push_target = [&](uint16_t file_idx, const tensor_target & t) -> bool {
        if (file_idx >= n_files || t.nbytes == 0) {
            return t.nbytes == 0 && file_idx < n_files;
        }
        if (t.file_offs < data_offsets[file_idx] ||
            t.file_offs + t.nbytes < t.file_offs ||
            t.file_offs + t.nbytes > file_sizes[file_idx]) {
            LLAMA_LOG_ERROR("%s: stream target out of bounds for file %u (offs=%zu len=%zu data_off=%zu size=%zu)\n",
                            __func__, file_idx, t.file_offs, t.nbytes, data_offsets[file_idx], file_sizes[file_idx]);
            return false;
        }
        if (t.tensor != nullptr && t.transform_fn == nullptr) {
            if (t.dst_offs + t.nbytes < t.dst_offs || t.dst_offs + t.nbytes > t.dst_nbytes) {
                LLAMA_LOG_ERROR("%s: stream target exceeds tensor '%s' bounds (dst_offs=%zu len=%zu tensor_bytes=%zu)\n",
                                __func__, ggml_get_name(t.tensor), t.dst_offs, t.nbytes, t.dst_nbytes);
                return false;
            }
        }
        targets_by_file[file_idx].push_back(t);
        return true;
    };

    if (has_custom_source) {
        struct collected_item {
            ggml_tensor *                   dst;
            llama_model_stream_target_desc  desc;
        };
        std::vector<collected_item> collected;
        llama_model_stream_target_sink sink = {};
        sink.add_target = [](void * ctx, ggml_tensor * dst, const llama_model_stream_target_desc * desc) -> bool {
            if (!desc) {
                return false;
            }
            auto * vec = static_cast<std::vector<collected_item> *>(ctx);
            vec->push_back({ dst, *desc });
            return true;
        };

        for (const auto & [ctx, bufs] : ctx_bufs) {
            (void) bufs;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != nullptr; cur = ggml_get_next_tensor(ctx, cur)) {
                collected.clear();
                if (!stream_source->register_tensor(cur, &sink, &collected, stream_source->user_data) || collected.empty()) {
                    LLAMA_LOG_ERROR("%s: failed to register stream target(s) for tensor '%s'\n", __func__, ggml_get_name(cur));
                    return false;
                }
                const auto plc = classify_tensor(cur);
                const size_t dst_nbytes = ggml_nbytes(cur);

                bool has_transform = false;
                size_t total_direct_src = 0;
                for (const auto & item : collected) {
                    if (item.dst != cur) {
                        LLAMA_LOG_ERROR("%s: register_tensor returned mismatched dst tensor for '%s'\n", __func__, ggml_get_name(cur));
                        return false;
                    }
                    if (item.desc.transform != nullptr) {
                        has_transform = true;
                    } else {
                        total_direct_src += item.desc.src_bytes;
                    }
                }
                if (!has_transform && total_direct_src != dst_nbytes) {
                    LLAMA_LOG_ERROR("%s: direct stream targets for '%s' sum to %zu bytes, expected %zu\n",
                                    __func__, ggml_get_name(cur), total_direct_src, dst_nbytes);
                    return false;
                }

                std::shared_ptr<full_staging_state> shared_full_stage;
                if (!has_transform && plc.needs_full_staging) {
                    shared_full_stage = std::make_shared<full_staging_state>(dst_nbytes);
                }

                for (const auto & item : collected) {
                    std::shared_ptr<full_staging_state> stage;
                    if (item.desc.transform != nullptr) {
                        stage = std::make_shared<full_staging_state>(item.desc.src_bytes);
                    } else {
                        stage = shared_full_stage;
                    }
                    tensor_target tt {
                        item.desc.file_offset,
                        item.desc.src_bytes,
                        0,
                        cur,
                        item.desc.dst_offset,
                        dst_nbytes,
                        plc.is_host,
                        plc.needs_full_staging && item.desc.transform == nullptr,
                        plc.async_dev_idx,
                        std::move(stage),
                        item.desc.transform,
                        item.desc.transform_user_data,
                    };
                    if (!validate_and_push_target(item.desc.file_idx, tt)) {
                        return false;
                    }
                }
            }
        }

        if (stream_source->register_extra) {
            collected.clear();
            if (!stream_source->register_extra(&sink, &collected, stream_source->user_data)) {
                LLAMA_LOG_ERROR("%s: register_extra failed\n", __func__);
                return false;
            }
            for (const auto & item : collected) {
                if (item.dst != nullptr || item.desc.transform == nullptr) {
                    LLAMA_LOG_ERROR("%s: register_extra requires dst == NULL and non-null transform\n", __func__);
                    return false;
                }
                tensor_target tt {
                    item.desc.file_offset,
                    item.desc.src_bytes,
                    0,
                    nullptr,
                    0,
                    0,
                    true,
                    false,
                    -1,
                    std::make_shared<full_staging_state>(item.desc.src_bytes),
                    item.desc.transform,
                    item.desc.transform_user_data,
                };
                if (!validate_and_push_target(item.desc.file_idx, tt)) {
                    return false;
                }
            }
        }
    } else {
        for (const auto & [ctx, bufs] : ctx_bufs) {
            (void) bufs;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != nullptr; cur = ggml_get_next_tensor(ctx, cur)) {
                const auto * weight = get_weight(ggml_get_name(cur));
                if (weight == nullptr || weight->idx >= n_files) {
                    continue;
                }
                const size_t nbytes = ggml_nbytes(cur);
                const auto   plc    = classify_tensor(cur);
                std::shared_ptr<full_staging_state> full_stage;
                if (plc.needs_full_staging) {
                    full_stage = std::make_shared<full_staging_state>(nbytes);
                }
                tensor_target tt {
                    weight->offs,
                    nbytes,
                    0,
                    cur,
                    0,
                    nbytes,
                    plc.is_host,
                    plc.needs_full_staging,
                    plc.async_dev_idx,
                    std::move(full_stage),
                    nullptr,
                    nullptr,
                };
                if (!validate_and_push_target(weight->idx, tt)) {
                    return false;
                }
            }
        }
    }

    for (auto & vec : targets_by_file) {
        std::sort(vec.begin(), vec.end(), [](const tensor_target & a, const tensor_target & b) {
            return a.file_offs < b.file_offs;
        });
        size_t max_end = 0;
        for (auto & t : vec) {
            max_end = std::max(max_end, t.file_offs + t.nbytes);
            t.prefix_max_end = max_end;
        }
    }

    const size_t staging_cap = chunk_bytes > 0
        ? std::max<size_t>(1024 * 1024, chunk_bytes)
        : size_t(8) * 1024 * 1024;

    struct worker_slot {
        std::array<ggml_backend_buffer_t, 2>                              pinned_bufs     = {nullptr, nullptr};
        std::array<std::vector<uint8_t>, 2>                               fallback_bufs;
        std::array<void *, 2>                                             ptrs            = {nullptr, nullptr};
        std::array<ggml_backend_t, MAX_ASYNC_DEVS>                        upload_backends = {};
        std::array<bool, MAX_ASYNC_DEVS>                                  dev_attempted   = {};
        std::array<std::array<ggml_backend_event_t, MAX_ASYNC_DEVS>, 2>   events          = {};
        std::array<std::array<bool, MAX_ASYNC_DEVS>, 2>                   event_recorded  = {};
        bool                                                              is_pinned       = false;
        int                                                               next_buf        = 0;
        bool                                                              initialized     = false;
    };

    struct stream_state {
        std::vector<std::vector<tensor_target>> & targets_by_file;
        const std::vector<ggml_backend_dev_t> &   async_devs;
        ggml_backend_buffer_type_t                host_buft;
        size_t                                    staging_cap;
        std::array<worker_slot, MAX_WORKERS>      slots;
        std::mutex                                init_mtx;
        std::mutex                                sync_set_mtx;
        std::mutex                                progress_mtx;
        std::atomic<size_t>                       bytes_transferred{0};
        size_t                                    total_stream_bytes = 0;
        llama_progress_callback                   progress_cb;
        void *                                    progress_ud;
        bool                                      check_tensors = false;
        std::atomic<bool>                         validation_failed{false};
        std::atomic<bool>                         cancelled{false};

        ~stream_state() {
            for (auto & s : slots) {
                if (!s.initialized) {
                    continue;
                }
                for (int b = 0; b < 2; ++b) {
                    for (size_t d = 0; d < async_devs.size(); ++d) {
                        if (s.events[b][d]) {
                            if (s.event_recorded[b][d]) {
                                ggml_backend_event_synchronize(s.events[b][d]);
                                s.event_recorded[b][d] = false;
                            }
                            ggml_backend_event_free(s.events[b][d]);
                            s.events[b][d] = nullptr;
                        }
                    }
                    if (s.pinned_bufs[b]) {
                        ggml_backend_buffer_free(s.pinned_bufs[b]);
                        s.pinned_bufs[b] = nullptr;
                    }
                }
                for (size_t d = 0; d < async_devs.size(); ++d) {
                    if (s.upload_backends[d]) {
                        ggml_backend_free(s.upload_backends[d]);
                        s.upload_backends[d] = nullptr;
                    }
                }
            }
        }
    };

    size_t total_stream_bytes = 0;
    for (size_t i = 0; i < n_files; ++i) {
        if (file_sizes[i] > data_offsets[i]) {
            total_stream_bytes += file_sizes[i] - data_offsets[i];
        }
    }

    stream_state state {
        targets_by_file,
        async_devs,
        host_buft,
        staging_cap,
        {},
        {},
        {},
        {},
        0,
        total_stream_bytes,
        progress_callback,
        progress_callback_user_data,
        check_tensors,
        false,
        false,
    };

    llama_model_stream_loader_ops ops = {};
    ops.acquire_buffer = [](void * raw_ctx, int worker_id, int * out_buf_id, void ** out_ptr, size_t * out_cap) -> bool {
        auto * st = static_cast<stream_state *>(raw_ctx);
        if (worker_id < 0 || worker_id >= MAX_WORKERS) {
            return false;
        }
        auto & slot = st->slots[worker_id];
        if (!slot.initialized) {
            std::lock_guard<std::mutex> lock(st->init_mtx);
            if (!slot.initialized) {
                bool pinned_ok = false;
                if (!st->async_devs.empty() && st->host_buft) {
                    pinned_ok = true;
                    for (int b = 0; b < 2; ++b) {
                        slot.pinned_bufs[b] = ggml_backend_buft_alloc_buffer(st->host_buft, st->staging_cap);
                        if (!slot.pinned_bufs[b]) {
                            pinned_ok = false;
                            break;
                        }
                        slot.ptrs[b] = ggml_backend_buffer_get_base(slot.pinned_bufs[b]);
                    }
                    if (!pinned_ok) {
                        for (int b = 0; b < 2; ++b) {
                            if (slot.pinned_bufs[b]) {
                                ggml_backend_buffer_free(slot.pinned_bufs[b]);
                                slot.pinned_bufs[b] = nullptr;
                            }
                            slot.ptrs[b] = nullptr;
                        }
                    }
                }
                slot.is_pinned = pinned_ok;
                if (!pinned_ok) {
                    for (int b = 0; b < 2; ++b) {
                        slot.fallback_bufs[b].resize(st->staging_cap);
                        slot.ptrs[b] = slot.fallback_bufs[b].data();
                    }
                }
                slot.initialized = true;
            }
        }

        const int buf_id = slot.next_buf;
        slot.next_buf ^= 1;
        for (size_t d = 0; d < st->async_devs.size(); ++d) {
            if (slot.event_recorded[buf_id][d] && slot.events[buf_id][d]) {
                ggml_backend_event_synchronize(slot.events[buf_id][d]);
                slot.event_recorded[buf_id][d] = false;
            }
        }
        *out_buf_id = buf_id;
        *out_ptr    = slot.ptrs[buf_id];
        *out_cap    = st->staging_cap;
        return true;
    };

    ops.submit_chunk = [](void * raw_ctx, int worker_id, int buf_id, uint16_t file_idx, size_t file_offset, size_t n_bytes) -> bool {
        auto * st = static_cast<stream_state *>(raw_ctx);
        if (worker_id < 0 || worker_id >= MAX_WORKERS || buf_id < 0 || buf_id > 1 || file_idx >= st->targets_by_file.size()) {
            return false;
        }
        if (st->cancelled.load(std::memory_order_relaxed) || st->validation_failed.load(std::memory_order_relaxed)) {
            return false;
        }
        auto & slot = st->slots[worker_id];
        const auto & targets = st->targets_by_file[file_idx];
        const uint8_t * src_base = static_cast<const uint8_t *>(slot.ptrs[buf_id]);
        const size_t chunk_end = file_offset + n_bytes;

        auto apply_transform_and_upload = [&](const tensor_target & tgt, const void * raw_src) -> bool {
            if (tgt.tensor == nullptr) {
                if (!tgt.transform_fn(raw_src, tgt.nbytes, nullptr, 0, tgt.transform_ud)) {
                    LLAMA_LOG_ERROR("%s: streamed verification failed at file_offs=%zu\n", __func__, tgt.file_offs);
                    st->validation_failed.store(true, std::memory_order_relaxed);
                    return false;
                }
                return true;
            }
            if (tgt.is_host) {
                if (!tgt.transform_fn(raw_src, tgt.nbytes, tgt.tensor->data, tgt.dst_nbytes, tgt.transform_ud) ||
                    (st->check_tensors && !ggml_validate_row_data(tgt.tensor->type, tgt.tensor->data, tgt.dst_nbytes))) {
                    LLAMA_LOG_ERROR("%s: tensor '%s' transform/validation failed\n", __func__, ggml_get_name(tgt.tensor));
                    st->validation_failed.store(true, std::memory_order_relaxed);
                    return false;
                }
                return true;
            }
            std::vector<uint8_t> out(tgt.dst_nbytes);
            if (!tgt.transform_fn(raw_src, tgt.nbytes, out.data(), tgt.dst_nbytes, tgt.transform_ud) ||
                (st->check_tensors && !ggml_validate_row_data(tgt.tensor->type, out.data(), tgt.dst_nbytes))) {
                LLAMA_LOG_ERROR("%s: tensor '%s' transform/validation failed\n", __func__, ggml_get_name(tgt.tensor));
                st->validation_failed.store(true, std::memory_order_relaxed);
                return false;
            }
            std::lock_guard<std::mutex> lock(st->sync_set_mtx);
            ggml_backend_tensor_set(tgt.tensor, out.data(), 0, tgt.dst_nbytes);
            return true;
        };

        if (n_bytes > 0 && !targets.empty()) {
            auto it = std::lower_bound(targets.begin(), targets.end(), file_offset,
                [](const tensor_target & t, size_t off) {
                    return t.prefix_max_end <= off;
                });

            std::array<bool, MAX_ASYNC_DEVS> used_async_dev = {};
            for (; it != targets.end(); ++it) {
                if (it->file_offs >= chunk_end) {
                    break;
                }
                const size_t t_end       = it->file_offs + it->nbytes;
                const size_t slice_start = std::max(file_offset, it->file_offs);
                const size_t slice_end   = std::min(chunk_end, t_end);
                if (slice_start >= slice_end) {
                    continue;
                }
                const size_t copy_len       = slice_end - slice_start;
                const size_t in_chunk_off   = slice_start - file_offset;
                const size_t tensor_rel_off = slice_start - it->file_offs;
                const void * src_ptr        = src_base + in_chunk_off;

                if (it->transform_fn != nullptr) {
                    if (tensor_rel_off == 0 && copy_len == it->nbytes) {
                        if (!apply_transform_and_upload(*it, src_ptr)) {
                            return false;
                        }
                        it->full_stage->remaining.store(0, std::memory_order_release);
                    } else {
                        uint8_t * stage_ptr = nullptr;
                        {
                            std::lock_guard<std::mutex> lock(it->full_stage->mtx);
                            if (it->full_stage->buf.empty()) {
                                it->full_stage->buf.resize(it->nbytes);
                            }
                            stage_ptr = it->full_stage->buf.data();
                        }
                        std::memcpy(stage_ptr + tensor_rel_off, src_ptr, copy_len);
                        if (it->full_stage->remaining.fetch_sub(copy_len, std::memory_order_acq_rel) == copy_len) {
                            const bool ok = apply_transform_and_upload(*it, stage_ptr);
                            {
                                std::lock_guard<std::mutex> lock(it->full_stage->mtx);
                                std::vector<uint8_t>().swap(it->full_stage->buf);
                            }
                            if (!ok) {
                                return false;
                            }
                        }
                    }
                } else if (it->is_host) {
                    std::memcpy(static_cast<uint8_t *>(it->tensor->data) + it->dst_offs + tensor_rel_off, src_ptr, copy_len);
                } else if (it->needs_full_staging) {
                    if (it->dst_offs == 0 && tensor_rel_off == 0 && copy_len == it->dst_nbytes) {
                        // Fast path: entire tensor fits inside this chunk, no temporary buffer needed.
                        if (st->check_tensors && !ggml_validate_row_data(it->tensor->type, src_ptr, it->dst_nbytes)) {
                            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(it->tensor));
                            st->validation_failed.store(true, std::memory_order_relaxed);
                            return false;
                        }
                        ggml_backend_tensor_set(it->tensor, src_ptr, 0, it->dst_nbytes);
                        it->full_stage->remaining.store(0, std::memory_order_release);
                    } else {
                        uint8_t * stage_ptr = nullptr;
                        {
                            std::lock_guard<std::mutex> lock(it->full_stage->mtx);
                            if (it->full_stage->buf.empty()) {
                                it->full_stage->buf.resize(it->dst_nbytes);
                            }
                            stage_ptr = it->full_stage->buf.data();
                        }
                        std::memcpy(stage_ptr + it->dst_offs + tensor_rel_off, src_ptr, copy_len);
                        if (it->full_stage->remaining.fetch_sub(copy_len, std::memory_order_acq_rel) == copy_len) {
                            const bool valid = !st->check_tensors ||
                                               ggml_validate_row_data(it->tensor->type, stage_ptr, it->dst_nbytes);
                            if (valid) {
                                ggml_backend_tensor_set(it->tensor, stage_ptr, 0, it->dst_nbytes);
                            }
                            {
                                std::lock_guard<std::mutex> lock(it->full_stage->mtx);
                                std::vector<uint8_t>().swap(it->full_stage->buf);
                            }
                            if (!valid) {
                                LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(it->tensor));
                                st->validation_failed.store(true, std::memory_order_relaxed);
                                return false;
                            }
                        }
                    }
                } else {
                    const size_t dst_off = it->dst_offs + tensor_rel_off;
                    const int d = it->async_dev_idx;
                    if (slot.is_pinned && d >= 0 && static_cast<size_t>(d) < st->async_devs.size()) {
                        if (!slot.dev_attempted[d]) {
                            std::lock_guard<std::mutex> lock(st->init_mtx);
                            if (!slot.dev_attempted[d]) {
                                ggml_backend_dev_t dev = st->async_devs[d];
                                slot.upload_backends[d] = ggml_backend_dev_init(dev, nullptr);
                                if (slot.upload_backends[d]) {
                                    for (int b = 0; b < 2; ++b) {
                                        slot.events[b][d] = ggml_backend_event_new(dev);
                                    }
                                    if (!slot.events[0][d] || !slot.events[1][d]) {
                                        for (int b = 0; b < 2; ++b) {
                                            if (slot.events[b][d]) {
                                                ggml_backend_event_free(slot.events[b][d]);
                                                slot.events[b][d] = nullptr;
                                            }
                                        }
                                        ggml_backend_free(slot.upload_backends[d]);
                                        slot.upload_backends[d] = nullptr;
                                    }
                                }
                                slot.dev_attempted[d] = true;
                            }
                        }
                        if (slot.upload_backends[d]) {
                            ggml_backend_tensor_set_async(slot.upload_backends[d], it->tensor, src_ptr, dst_off, copy_len);
                            used_async_dev[d] = true;
                            continue;
                        }
                    }
                    std::lock_guard<std::mutex> lock(st->sync_set_mtx);
                    ggml_backend_tensor_set(it->tensor, src_ptr, dst_off, copy_len);
                }
            }

            for (size_t d = 0; d < st->async_devs.size(); ++d) {
                if (used_async_dev[d] && slot.events[buf_id][d]) {
                    ggml_backend_event_record(slot.events[buf_id][d], slot.upload_backends[d]);
                    slot.event_recorded[buf_id][d] = true;
                }
            }
        }

        const size_t done = st->bytes_transferred.fetch_add(n_bytes, std::memory_order_relaxed) + n_bytes;
        if (st->progress_cb && st->total_stream_bytes > 0) {
            std::lock_guard<std::mutex> lock(st->progress_mtx);
            const float prog = std::min(1.0f, static_cast<float>(done) / static_cast<float>(st->total_stream_bytes));
            if (!st->progress_cb(prog, st->progress_ud)) {
                st->cancelled.store(true, std::memory_order_relaxed);
                return false;
            }
        }
        return true;
    };

    const bool stream_ok = stream_fn(&ops, &state, static_cast<uint16_t>(n_files), data_offsets.data(), stream_user_data);

    // Synchronize all outstanding async GPU DMAs before returning
    for (auto & s : state.slots) {
        if (!s.initialized) {
            continue;
        }
        for (int b = 0; b < 2; ++b) {
            for (size_t d = 0; d < async_devs.size(); ++d) {
                if (s.events[b][d] && s.event_recorded[b][d]) {
                    ggml_backend_event_synchronize(s.events[b][d]);
                    s.event_recorded[b][d] = false;
                }
            }
        }
    }

    if (state.validation_failed.load()) {
        throw std::runtime_error("found tensors with invalid data");
    }

    if (!stream_ok || state.cancelled.load()) {
        return false;
    }

    for (const auto & vec : targets_by_file) {
        for (const auto & t : vec) {
            if ((t.needs_full_staging || t.transform_fn != nullptr) && t.full_stage &&
                t.full_stage->remaining.load(std::memory_order_acquire) != 0) {
                LLAMA_LOG_ERROR("%s: incomplete streamed data for tensor '%s' (%zu bytes missing)\n",
                                __func__, t.tensor ? ggml_get_name(t.tensor) : "(marker)", t.full_stage->remaining.load());
                return false;
            }
        }
    }

    if (check_tensors) {
        std::vector<uint8_t> tmp;
        std::unordered_set<const ggml_tensor *> checked;
        for (const auto & vec : targets_by_file) {
            for (const auto & t : vec) {
                if (!t.tensor || t.needs_full_staging || t.transform_fn != nullptr || !checked.insert(t.tensor).second) {
                    // Already validated during staging/transform or previously checked.
                    continue;
                }
                const void * ptr = nullptr;
                if (t.is_host) {
                    ptr = t.tensor->data;
                } else {
                    tmp.resize(t.dst_nbytes);
                    ggml_backend_tensor_get(t.tensor, tmp.data(), 0, t.dst_nbytes);
                    ptr = tmp.data();
                }
                if (!ggml_validate_row_data(t.tensor->type, ptr, t.dst_nbytes)) {
                    throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(t.tensor)));
                }
            }
        }
    }

    size_done = size_data;
    if (progress_callback) {
        return progress_callback(1.0f, progress_callback_user_data);
    }
    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
    }
}
