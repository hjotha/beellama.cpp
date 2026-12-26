find_package(Threads REQUIRED)

llama_add_compile_flags()

find_package(Python3 COMPONENTS Interpreter QUIET)

if (Python3_Interpreter_FOUND)
    if (UNIX)
        add_test(NAME test-server-prompt-cleanup
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-server-prompt-cleanup.py)
        add_test(NAME test-adaptive-native-companion
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-adaptive-native-companion.py)
        add_test(NAME test-legacy-native-stream-layout
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-legacy-native-stream-layout.py)
        add_test(NAME test-rkva-companion-context
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-rkva-companion-context.py)
        add_test(NAME test-native-companion-acceptance
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/xbox/tests/native_companion_acceptance_test.py)
        add_test(NAME test-native-companion-hardware-self-test
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/xbox/tests/native_companion_hardware.py --self-test)
        set_tests_properties(test-server-prompt-cleanup test-adaptive-native-companion test-legacy-native-stream-layout test-rkva-companion-context test-native-companion-acceptance test-native-companion-hardware-self-test PROPERTIES LABELS main TIMEOUT 60)
    endif()
    add_test(NAME test-rkva-rowlane-uniform
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-rkva-rowlane-uniform.py)
    set_tests_properties(test-rkva-rowlane-uniform PROPERTIES LABELS main TIMEOUT 30)

    # Hardware-free timing/provenance qualification for the RKVA benchmark.
    add_test(
        NAME test-rkva-range-benchmark-harness
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} -m unittest discover
            -s ${PROJECT_SOURCE_DIR}/tools/xbox/tests -p test_bench_rkva_range.py)
    set_tests_properties(test-rkva-range-benchmark-harness PROPERTIES LABELS main TIMEOUT 30)

    add_test(
        NAME test-save-load-state-result-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-save-load-state-result-static.py)
    set_property(TEST test-save-load-state-result-static PROPERTY LABELS main)

    add_test(
        NAME test-release-workflow-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-release-workflow-static.py)
    set_property(TEST test-release-workflow-static PROPERTY LABELS main)

    add_test(
        NAME test-release-ui-output
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-release-ui-output.py)
    set_property(TEST test-release-ui-output PROPERTY LABELS main)

    add_test(
        NAME test-ui-assets
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-ui-assets.py)
    set_property(TEST test-ui-assets PROPERTY LABELS main)

    add_test(
        NAME test-cache-build-deadline
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cache-build-deadline.py)
    set_property(TEST test-cache-build-deadline PROPERTY LABELS main)

    add_test(
        NAME test-verify-windows-package
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-verify-windows-package.py)
    set_property(TEST test-verify-windows-package PROPERTY LABELS main)

    # Hardware-free checks of the inert Xbox console qualification controller.
    add_test(
        NAME test-xbox-snapshot-console-qual
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-xbox-snapshot-console-qual.py)
    set_property(TEST test-xbox-snapshot-console-qual PROPERTY LABELS main)

    # Host-side producer for the console qualification expectation. Reads a
    # real SQLite/journal/object attempt; never invents session/fence values.
    add_test(
        NAME test-rkva-host-expect
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-rkva-host-expect.py)
    set_property(TEST test-rkva-host-expect PROPERTY LABELS main)

    # Source-level guard placement: the probe action, listener provider and
    # engine accessor stay behind XLLAMA_QUAL_PROBE; HELLO advertises nothing.
    add_test(
        NAME test-rkva-qual-probe-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-rkva-qual-probe-static.py)
    set_property(TEST test-rkva-qual-probe-static PROPERTY LABELS main)

    # Blocker 7 static guards: default-off CMake wiring, AppContainer/ACL source
    # invariants, no logging in the store, and the pin-before-auth WDP order.
    add_test(
        NAME test-rkva-peer-identity-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-rkva-peer-identity-static.py)
    set_property(TEST test-rkva-peer-identity-static PROPERTY LABELS main)

    # CPU-only checks of the pinned WDP peer-identity evidence helper.
    add_test(
        NAME test-rkva-peer-identity-wdp
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-rkva-peer-identity-wdp.py)
    set_property(TEST test-rkva-peer-identity-wdp PROPERTY LABELS main)

    add_test(
        NAME test-backend-ops-seed-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-backend-ops-seed-static.py)
    set_property(TEST test-backend-ops-seed-static PROPERTY LABELS main)

    add_test(
        NAME test-metal-low-bit-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-metal-low-bit-static.py)
    set_property(TEST test-metal-low-bit-static PROPERTY LABELS main)

    add_test(
        NAME test-arm-cpu-feats-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-arm-cpu-feats-static.py)
    set_property(TEST test-arm-cpu-feats-static PROPERTY LABELS main)

    add_test(
        NAME test-cuda-graph-source-properties-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-graph-source-properties-static.py)
    set_property(TEST test-cuda-graph-source-properties-static PROPERTY LABELS cuda)

    add_test(
        NAME test-cuda-graph-policy-source-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-graph-policy-source-static.py)
    set_property(TEST test-cuda-graph-policy-source-static PROPERTY LABELS main)

    add_test(
        NAME test-std-kv-tail-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-std-kv-tail-static.py)
    set_property(TEST test-std-kv-tail-static PROPERTY LABELS main)

    add_test(
        NAME test-removed-cache-types-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-removed-cache-types-static.py)
    set_property(TEST test-removed-cache-types-static PROPERTY LABELS main)

    add_test(
        NAME test-cache-type-redirects-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cache-type-redirects-static.py)
    set_property(TEST test-cache-type-redirects-static PROPERTY LABELS main)

    add_test(
        NAME test-issue41-regressions-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-issue41-regressions-static.py)
    set_property(TEST test-issue41-regressions-static PROPERTY LABELS cuda)

    add_test(
        NAME test-cuda-mmq-low-bit-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-mmq-low-bit-static.py)
    set_property(TEST test-cuda-mmq-low-bit-static PROPERTY LABELS cuda)

    add_test(
        NAME test-hip-shuffle-compat-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-hip-shuffle-compat-static.py)
    set_property(TEST test-hip-shuffle-compat-static PROPERTY LABELS hip)

    add_test(
        NAME test-upstream-dflash-only-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-upstream-dflash-only-static.py)
    set_property(TEST test-upstream-dflash-only-static PROPERTY LABELS main)

    add_test(
        NAME test-server-loop-guard-checkpoint-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-server-loop-guard-checkpoint-static.py)
    set_property(TEST test-server-loop-guard-checkpoint-static PROPERTY LABELS main)

    add_test(
        NAME test-server-terminal-error-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-server-terminal-error-static.py)
    set_property(TEST test-server-terminal-error-static PROPERTY LABELS main)

    add_test(
        NAME test-native-refs-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-native-refs-static.py)
    set_property(TEST test-native-refs-static PROPERTY LABELS main)

    add_test(
        NAME test-native-retire-wdp
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-native-retire-wdp.py)
    set_tests_properties(test-native-retire-wdp PROPERTIES LABELS main TIMEOUT 30)

    if (LLAMA_BUILD_TOOLS)
        add_test(
            NAME test-native-refs-retire-cli
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-native-refs-retire-cli.py
                $<TARGET_FILE:llama-native-refs>)
        set_tests_properties(test-native-refs-retire-cli PROPERTIES LABELS main TIMEOUT 120)
    endif()

    add_test(
        NAME test-spec-cession-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-spec-cession-static.py)
    set_property(TEST test-spec-cession-static PROPERTY LABELS main)

    add_test(
        NAME test-upstream-merge-keepers-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-upstream-merge-keepers-static.py)
    set_property(TEST test-upstream-merge-keepers-static PROPERTY LABELS main)

    foreach(meta_static_test IN ITEMS
            meta-context-headroom
            meta-gqa-split
            meta-softmax-split
            meta-host-boundary
            dflash2-selector-placement
            windows-meta-stack)
        add_test(
            NAME test-${meta_static_test}-static
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-${meta_static_test}-static.py)
        set_property(TEST test-${meta_static_test}-static PROPERTY LABELS main)
    endforeach()

    add_test(
        NAME test-kvarn-eager-workspace-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-eager-workspace-static.py)
    set_property(TEST test-kvarn-eager-workspace-static PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-d64-parallel-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-d64-parallel-static.py)
    set_property(TEST test-kvarn-d64-parallel-static PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-rollback-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-rollback-static.py)
    set_property(TEST test-kvarn-rollback-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-mtp-sharing-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-mtp-sharing-static.py)
    set_property(TEST test-kvarn-mtp-sharing-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-fit-fail-closed-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-fit-fail-closed-static.py)
    set_property(TEST test-kvarn-fit-fail-closed-static PROPERTY LABELS main)

    add_test(
        NAME test-cuda-graph-chunk-transaction
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-graph-chunk-transaction.py)
    set_property(TEST test-cuda-graph-chunk-transaction PROPERTY LABELS main)

    add_test(
        NAME test-cuda-fa-metadata-policy
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-fa-metadata-policy.py)
    set_property(TEST test-cuda-fa-metadata-policy PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-port-safety-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-port-safety-static.py)
    set_property(TEST test-kvarn-port-safety-static PROPERTY LABELS cuda)

    add_test(
        NAME test-qwen4exp-qsa-kvarn-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-qwen4exp-qsa-kvarn-static.py)
    set_property(TEST test-qwen4exp-qsa-kvarn-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-hip-tail-capability-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-hip-tail-capability-static.py)
    set_property(TEST test-kvarn-hip-tail-capability-static PROPERTY LABELS hip)

    add_test(
        NAME test-cuda-binary-equivalence
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-binary-equivalence.py)
    set_property(TEST test-cuda-binary-equivalence PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-hip-runtime-validation
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-hip-runtime-validation.py ${PROJECT_SOURCE_DIR})
    set_property(TEST test-kvarn-hip-runtime-validation PROPERTY LABELS main)
endif()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

llama_build_and_test(test-io-write-host.cpp LINK ggml)

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

# dspark loader gate for the GIDD log-SNR metadata contract: conditioning=true
# requires finite, ordered min/max_log_snr (src/models/dspark.cpp
# load_arch_hparams). Wired into `ctest` but skips (exit 0) until the tiny
# random-weight variant suite is generated into the build tree:
#   python3 tests/gen-tiny-dspark.py --suite <build>/tests/dspark-logsnr-variants
llama_build_and_test(test-dspark-logsnr-meta.cpp LABEL "model"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/dspark-logsnr-variants")

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

# Keep the legacy suites for Bee API, result, tail, and recurrent regressions.
llama_build(test-save-load-state.cpp)
llama_build(test-recurrent-state-rollback.cpp)

# Explicit real-model capacity/restore campaign; never run by default CTest.
llama_build(test-position-split-capacity.cpp)
target_include_directories(test-position-split-capacity PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-position-split-capacity PRIVATE cxx_std_17)

# Per-token native checkpoint pairing against the CPU structural oracle.
# Explicit model campaign only; never part of default CTest.
llama_build(test-position-split-teacher-pair.cpp)
target_include_directories(test-position-split-teacher-pair PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-position-split-teacher-pair PRIVATE cxx_std_17)
llama_build(test-llama-archs.cpp)
set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    target_compile_definitions(test-llama-archs PRIVATE TEST_LLAMA_ARCHS_INTERNAL)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-kv-tail-input.cpp)
    target_include_directories(test-kv-tail-input PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-nextn-flags.cpp)
    target_include_directories(test-nextn-flags PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-dflash-pipeline-candidate.cpp)
    llama_build_and_test(test-dflash-shadow-observation.cpp)
    llama_build_and_test(test-dflash-proposal.cpp)

    # Tiny Qwen4Exp (hc=4) target + DFlash2 drafter: pins the target-feature
    # capture to the HC stream mean on the completed layer and exercises the
    # prefill/decode/two-seq/rollback and common_speculative handoff paths.
    if (Python3_Interpreter_FOUND)
        set(QWEN4EXP_DFLASH_FIXTURE_DIR "${CMAKE_CURRENT_BINARY_DIR}/qwen4exp-dflash-fixture")
        file(MAKE_DIRECTORY "${QWEN4EXP_DFLASH_FIXTURE_DIR}")
        set(QWEN4EXP_DFLASH_FIXTURE_ARGS)
        if (GGML_CUDA)
            list(APPEND QWEN4EXP_DFLASH_FIXTURE_ARGS --d2d)
        endif()
        add_test(
            NAME generate-qwen4exp-dflash-fixture
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/gen-tiny-qwen4exp-hc.py
                "${QWEN4EXP_DFLASH_FIXTURE_DIR}" ${QWEN4EXP_DFLASH_FIXTURE_ARGS})
        set_tests_properties(generate-qwen4exp-dflash-fixture PROPERTIES
            LABELS "main model"
            ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/gguf-py"
            FIXTURES_SETUP qwen4exp-dflash-fixture)
        llama_build_and_test(test-qwen4exp-dflash-capture.cpp ARGS
            "${QWEN4EXP_DFLASH_FIXTURE_DIR}/qwen4exp-hc-target.gguf"
            "${QWEN4EXP_DFLASH_FIXTURE_DIR}/dflash2-draft.gguf")
        target_include_directories(test-qwen4exp-dflash-capture PRIVATE ${PROJECT_SOURCE_DIR}/src)
        set_tests_properties(test-qwen4exp-dflash-capture PROPERTIES
            FIXTURES_REQUIRED qwen4exp-dflash-fixture)
        if (GGML_CUDA)
            llama_build_and_test(test-dflash2-prefill-d2d.cpp LABEL cuda LINK llama ARGS
                "${QWEN4EXP_DFLASH_FIXTURE_DIR}/qwen4exp-hc-target.gguf"
                "${QWEN4EXP_DFLASH_FIXTURE_DIR}/dflash2-d2d-draft.gguf")
            target_include_directories(test-dflash2-prefill-d2d PRIVATE ${PROJECT_SOURCE_DIR}/src)
            set_tests_properties(test-dflash2-prefill-d2d PROPERTIES
                FIXTURES_REQUIRED qwen4exp-dflash-fixture
                SKIP_RETURN_CODE 77)
        endif()
    endif()

    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-dfly-fusion.cpp)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build(test-server-prompt-cache.cpp)
    target_include_directories(test-server-prompt-cache PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-prompt-cache PRIVATE server-context)
    llama_build(test-server-cache-reservation.cpp)
    target_include_directories(test-server-cache-reservation PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-cache-reservation PRIVATE server-context)
    llama_test(test-server-cache-reservation)
    llama_build_and_test(test-server-native-ram-transaction.cpp)
    target_include_directories(test-server-native-ram-transaction PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build(test-server-model-identity.cpp)
    llama_build(test-state-file-stream.cpp)
    target_include_directories(test-state-file-stream PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-state-file-stream PRIVATE server-context)
    llama_test(test-state-file-stream ARGS ${CMAKE_CURRENT_BINARY_DIR}/test-models/qwen35-mtp.gguf)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/state-file-tmp")
    set_tests_properties(test-state-file-stream PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}/state-file-tmp;CUDA_VISIBLE_DEVICES=;GGML_DISABLE_VULKAN=1")
    llama_build(test-route-state-lock.cpp)
    target_include_directories(test-route-state-lock PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-route-state-lock PRIVATE server-context)
    llama_test(test-route-state-lock)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/route-state-lock-tmp")
    set_tests_properties(test-route-state-lock PROPERTIES
        ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}/route-state-lock-tmp")
    llama_build(test-state-convert-q4-kvarn.cpp)
    target_include_directories(test-state-convert-q4-kvarn PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-state-convert-q4-kvarn PRIVATE server-context)
    llama_test(test-state-convert-q4-kvarn ARGS ${CMAKE_CURRENT_BINARY_DIR}/test-models/qwen35-mtp.gguf)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/state-convert-tmp")
    set_tests_properties(test-state-convert-q4-kvarn PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}/state-convert-tmp;CUDA_VISIBLE_DEVICES=;GGML_DISABLE_VULKAN=1")
    target_include_directories(test-server-model-identity PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-model-identity PRIVATE server-context cpp-httplib)
    llama_test(test-server-model-identity ARGS ${CMAKE_CURRENT_BINARY_DIR}/test-models/gemma2-dense.gguf)
    set_tests_properties(test-server-model-identity PROPERTIES FIXTURES_REQUIRED generate-models)
    if (DEFINED LLAMA_TEST_CACHE_MODEL)
        add_test(NAME test-server-prompt-cache COMMAND test-server-prompt-cache ${LLAMA_TEST_CACHE_MODEL})
    endif()
    if (DEFINED LLAMA_TEST_CACHE_LEGACY_MODEL)
        add_test(NAME test-server-prompt-cache-legacy-no-carry COMMAND test-server-prompt-cache ${LLAMA_TEST_CACHE_LEGACY_MODEL} legacy)
    endif()
    if (DEFINED LLAMA_TEST_CACHE_ISWA_MODEL)
        add_test(NAME test-server-prompt-cache-iswa COMMAND test-server-prompt-cache ${LLAMA_TEST_CACHE_ISWA_MODEL} iswa)
    endif()
    # TODO: disabled on loongarch64 because the ggml-ci node lacks Python 3.8
    if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
        llama_build_and_test(test-json-schema-to-grammar.cpp   WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        target_include_directories(test-json-schema-to-grammar PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    endif()
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-component PRIVATE server-context)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_test(test-llama-archs NAME test-lilicorr-state ARGS --test-lilicorr-state)
    llama_test(
        test-llama-archs
        NAME test-mtp-ubatch-sync
        LABEL main
        ARGS --test-mtp-ubatch-sync
    )
    llama_test(
        test-llama-archs
        NAME test-mtp-request-reset
        LABEL main
        ARGS --test-mtp-request-reset
    )
    llama_test(
        test-llama-archs
        NAME test-mtp-kvarn-routing
        LABEL main
        ARGS --test-mtp-kvarn-routing
    )
    llama_test(test-llama-archs NAME test-qwen4 LABEL main ARGS --test-qwen4)
    llama_test(
        test-llama-archs
        NAME test-mtp-qwen4exp
        LABEL main
        ARGS --test-mtp-qwen4exp
    )
    llama_test(test-llama-archs NAME test-mtp-qwen4exp-store-only LABEL main ARGS --test-mtp-qwen4exp)
    set_tests_properties(test-mtp-qwen4exp-store-only PROPERTIES ENVIRONMENT "LLAMA_MTP_KV_STORE_ONLY=1")
    llama_test(
        test-llama-archs
        NAME test-kvarn-state-restore
        LABEL main
        ARGS --test-kvarn-state-restore
    )
    llama_test(
        test-llama-archs
        NAME test-hybrid-iswa-kvarn
        LABEL main
        ARGS --test-hybrid-iswa-kvarn -s 12345
    )
    llama_test(
        test-llama-archs
        NAME test-qsa-exact-tail
        LABEL main
        ARGS --test-qsa-exact-tail -s 12345
    )
    llama_test(
        test-llama-archs
        NAME test-moe-cache-partial
        LABEL main
        ARGS --test-moe-cache-partial -s 12345
    )

    if (Python3_EXECUTABLE)
        add_test(NAME test-strata-trace
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-strata-trace.py $<TARGET_FILE:test-llama-archs>)
        set_property(TEST test-strata-trace PROPERTY LABELS main)
        add_test(NAME test-strata-prefill
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-strata-prefill.py
                $<TARGET_FILE:test-llama-archs> ${PROJECT_SOURCE_DIR}/scripts/strata-prefill-profile.py)
        set_property(TEST test-strata-prefill PROPERTY LABELS main)
    endif()

    set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
    file(MAKE_DIRECTORY "${MODEL_DIR}")

    if (LLAMA_BUILD_SERVER AND UNIX)
        llama_build(test-native-ack-model.cpp)
        llama_build(test-server-native-ack-integration.cpp)
        target_include_directories(test-server-native-ack-integration PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
        target_link_libraries(test-server-native-ack-integration PRIVATE server-context)
        # The TCP position split requires an actual CUDA device; opt-in only.
        if (LLAMA_TEST_NATIVE_ACK_GPU)
            llama_test(test-native-ack-model NAME test-native-ack-model-fixture ARGS "${MODEL_DIR}/qwen35-native-ack.gguf")
            set_tests_properties(test-native-ack-model-fixture PROPERTIES FIXTURES_SETUP native-ack-model)
            llama_test(test-server-native-ack-integration ARGS "${MODEL_DIR}/qwen35-native-ack.gguf")
            set_tests_properties(test-server-native-ack-integration PROPERTIES FIXTURES_REQUIRED native-ack-model TIMEOUT 180 ENVIRONMENT "GGML_NATIVE_ACK_TEST_GPU=1")
        endif()
    endif()

    llama_test(
        test-llama-archs
        NAME test-generate-models
        LABEL "main behavior backend"
        ARGS -o "${MODEL_DIR}"
    )
    set_tests_properties(test-generate-models PROPERTIES
        FIXTURES_SETUP generate-models
    )

    # Target model for test-speculative-rejection-sampling
    set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
    file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
    llama_test(
        test-llama-archs
        NAME test-generate-speculative-target
        LABEL main
        ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
    )
    set_tests_properties(
        test-generate-speculative-target
        PROPERTIES FIXTURES_SETUP speculative-model
    )

    # To avoid recreating the model use the fixture exclude any option:
    # -FA "^speculative-model$"
    llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
        -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

    # Test context state handling across all architectures, using the generated dummy models
    llama_test(
        test-llama-context
        LABEL "main behavior backend"
        ARGS --models "${MODEL_DIR}"
    )
    # abort on graph reallocations that the initial reserve should have covered
    set_tests_properties(test-llama-context PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )

    # Retain the full legacy recurrent architecture sweep alongside the consolidated suite.
    llama_test(
        test-recurrent-state-rollback
        LABEL main
        ARGS --models "${MODEL_DIR}"
    )
    set_tests_properties(test-recurrent-state-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-lfm2
        LABEL main
        ARGS -m "${MODEL_DIR}/lfm2-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-lfm2 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-dsv4
        LABEL main
        ARGS -m "${MODEL_DIR}/deepseek4-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-dsv4 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-kimi-k3
        LABEL main
        ARGS -m "${MODEL_DIR}/kimi-k3-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-kimi-k3 PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )

    # Test state save/load functionality across all architectures, using the generated dummy models
    llama_test(
        test-save-load-state
        NAME test-save-load-state-archs
        LABEL main
        ARGS --models "${MODEL_DIR}"
    )
    set_tests_properties(test-save-load-state-archs PROPERTIES FIXTURES_REQUIRED generate-models)

    set(QWEN35_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-qwen35")
    file(MAKE_DIRECTORY "${QWEN35_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-qwen35-models LABEL main
        ARGS -a "^qwen35$" -s 12345 -o "${QWEN35_MODEL_DIR}")
    set_tests_properties(test-generate-qwen35-models PROPERTIES FIXTURES_SETUP generate-qwen35-models)

    if (GGML_CPU)
        llama_build_and_test(test-paged-kv.cpp LINK llama ARGS "${QWEN35_MODEL_DIR}/qwen35-dense.gguf")
        set_tests_properties(test-paged-kv PROPERTIES FIXTURES_REQUIRED generate-qwen35-models)
        if (GGML_CUDA AND GGML_CUDA_KVARN)
            llama_test(test-paged-kv NAME test-paged-kv-cuda LABEL cuda
                ARGS "${QWEN35_MODEL_DIR}/qwen35-dense.gguf" CUDA0)
            set_tests_properties(test-paged-kv-cuda PROPERTIES
                FIXTURES_REQUIRED generate-qwen35-models SKIP_RETURN_CODE 77)
        endif()
    endif()

    foreach(mode target prepare-failure)
        llama_test(
            test-save-load-state
            NAME test-context-lifecycle-${mode}
            LABEL main
            ARGS --context-lifecycle ${mode} -m "${QWEN35_MODEL_DIR}/qwen35-dense.gguf"
                 -c 256 -b 16 -ub 16 -n 2 -t 2 --backend-sampling --fit off
        )
        set_tests_properties(test-context-lifecycle-${mode} PROPERTIES FIXTURES_REQUIRED generate-qwen35-models)
    endforeach()
    llama_test(
        test-save-load-state
        NAME test-context-lifecycle-yarn-zero-orig
        LABEL main
        ARGS --context-lifecycle target -m "${QWEN35_MODEL_DIR}/qwen35-dense.gguf"
             -c 256 -b 16 -ub 16 -n 2 -t 2 --backend-sampling --fit off
             --rope-scaling yarn --rope-scale 2 --override-kv qwen35.rope.scaling.original_context_length=int:0
    )
    set_tests_properties(test-context-lifecycle-yarn-zero-orig PROPERTIES FIXTURES_REQUIRED generate-qwen35-models)
    llama_test(
        test-save-load-state
        NAME test-context-lifecycle-mtp
        LABEL main
        ARGS --context-lifecycle mtp -m "${QWEN35_MODEL_DIR}/qwen35-mtp.gguf"
             -c 256 -b 16 -ub 16 -n 2 -t 2 --backend-sampling --fit off --load-mode none --no-repack
    )
    set_tests_properties(test-context-lifecycle-mtp PROPERTIES FIXTURES_REQUIRED generate-qwen35-models)
    llama_test(
        test-save-load-state
        NAME test-mtp-carry-state
        LABEL main
        ARGS --context-lifecycle mtp-state -m "${QWEN35_MODEL_DIR}/qwen35-mtp.gguf"
             -c 256 -b 16 -ub 16 -n 2 -t 2 --backend-sampling --fit off --load-mode none --no-repack
    )
    set_tests_properties(test-mtp-carry-state PROPERTIES FIXTURES_REQUIRED generate-qwen35-models)
    llama_test(
        test-save-load-state
        NAME test-mtp-context-cache-transfer
        LABEL main
        ARGS --context-lifecycle mtp-cache -m "${QWEN35_MODEL_DIR}/qwen35-mtp.gguf"
             -c 256 -b 16 -ub 16 -n 2 -t 2 --backend-sampling --fit off --load-mode none --no-repack
    )
    set_tests_properties(test-mtp-context-cache-transfer PROPERTIES FIXTURES_REQUIRED generate-qwen35-models)
    llama_test(
        test-save-load-state
        NAME test-mtp-target-only-bootstrap
        LABEL main
        ARGS --context-lifecycle mtp-bootstrap -m "${QWEN35_MODEL_DIR}/qwen35-mtp.gguf"
             -c 256 -b 16 -ub 16 -n 8 -t 2 --backend-sampling --fit off --load-mode none --no-repack
             --device none -ngl 0
    )
    set_tests_properties(test-mtp-target-only-bootstrap PROPERTIES FIXTURES_REQUIRED generate-qwen35-models)
    llama_test(
        test-save-load-state
        NAME test-mtp-bootstrap-native-rollback
        LABEL main
        ARGS --context-lifecycle mtp-bootstrap-multi -m "${QWEN35_MODEL_DIR}/qwen35-mtp.gguf"
             -c 256 -b 16 -ub 16 -n 8 -t 2 --backend-sampling --fit off --load-mode none --no-repack
             --device none -ngl 0
    )
    set_tests_properties(test-mtp-bootstrap-native-rollback PROPERTIES FIXTURES_REQUIRED generate-qwen35-models)
    if (GGML_CUDA AND GGML_CUDA_KVARN AND GGML_CUDA_FA)
        llama_test(test-save-load-state NAME test-mtp-bootstrap-kvarn-cuda LABEL cuda
            ARGS --context-lifecycle mtp-bootstrap-multi -m "${QWEN35_MODEL_DIR}/qwen35-mtp.gguf"
                 -c 256 -b 16 -ub 16 -n 8 -t 2 --backend-sampling --fit off --load-mode none --no-repack
                 --device CUDA0 -ngl 99 --flash-attn on -ctk kvarn4 -ctv kvarn4)
        set_tests_properties(test-mtp-bootstrap-kvarn-cuda PROPERTIES
            FIXTURES_REQUIRED generate-qwen35-models SKIP_REGULAR_EXPRESSION "invalid device: CUDA0")
    endif()
    llama_build(test-fusion.cpp)
endif()

if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

if (WIN32 AND BUILD_SHARED_LIBS)
llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)
endif()

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)

llama_build_and_test(test-kv-history.cpp)
target_include_directories(test-kv-history PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(test-kv-cache-tail.cpp ../src/llama-kv-cache-tail.cpp)
target_include_directories(test-kv-cache-tail PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-kv-tail-request.cpp ../src/llama-kv-tail-request.cpp ../src/llama-kvarn.cpp)
target_include_directories(test-kv-tail-request PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(test-fit-kvarn-tail.cpp ../common/fit-kvarn-tail.cpp)
target_include_directories(test-fit-kvarn-tail PRIVATE ${PROJECT_SOURCE_DIR}/common)
if (TARGET ggml-cpu)
    add_executable(test-backend-input-cache test-backend-input-cache.cpp)
    target_link_libraries(test-backend-input-cache PRIVATE ggml ggml-cpu)
    llama_test(test-backend-input-cache)
endif()

add_executable(test-meta-graph-reuse test-meta-graph-reuse.cpp)
target_link_libraries(test-meta-graph-reuse PRIVATE ggml)
llama_test(test-meta-graph-reuse)
llama_test(test-meta-graph-reuse NAME test-meta-kvarn-graph-reuse ARGS kvarn)
llama_test(test-meta-graph-reuse NAME test-meta-adjacent-arena-limit ARGS arena-cap)
llama_test(test-meta-graph-reuse NAME test-meta-cuda-graph-reuse LABEL cuda ARGS cuda)
llama_test(test-meta-graph-reuse NAME test-meta-kvarn-cuda-graph-reuse LABEL cuda ARGS kvarn-cuda)
llama_build_and_test(test-kv-cache-placement.cpp ../src/llama-kv-cache-placement.cpp)
target_include_directories(test-kv-cache-placement PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-kv-mixed-placement.cpp)
target_include_directories(test-kv-mixed-placement PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-kv-mixed-mtp-budget.cpp)
target_include_directories(test-kv-mixed-mtp-budget PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
llama_build_and_test(test-kv-mixed-mtp-params.cpp)
target_include_directories(test-kv-mixed-mtp-params PRIVATE ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
llama_test(test-kv-mixed-mtp-params NAME test-mtp-sidecar-weight-reserve LABEL main)
set_tests_properties(test-mtp-sidecar-weight-reserve PROPERTIES ENVIRONMENT "LLAMA_MTP_RESERVE_WEIGHTS=1")
llama_build_and_test(test-kv-qx-convert.cpp)
target_include_directories(test-kv-qx-convert PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-kv-kvarn-materializer.cpp)
target_include_directories(test-kv-kvarn-materializer PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-kv-mixed-state.cpp)
target_include_directories(test-kv-mixed-state PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-kv-mixed-state-stream.cpp)
target_include_directories(test-kv-mixed-state-stream PRIVATE ${PROJECT_SOURCE_DIR}/src)
# The IO adapter's no-read/no-write assertions must interpose calls from the
# adapter translation units themselves. GNU ld/lld --wrap is available for
# Linux GCC/Clang only; unsupported platforms skip this instrumentation target
# instead of building a test whose central assertions would be meaningless.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
        AND NOT GGML_BACKEND_DL AND GGML_CPU)
    add_executable(test-kv-mixed-io
        test-kv-mixed-io.cpp
        ../src/llama-kv-mixed-io.cpp
        ../src/llama-kv-mixed-state.cpp
        ../src/llama-kv-mixed-state-stream.cpp)
    target_include_directories(test-kv-mixed-io PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_features(test-kv-mixed-io PRIVATE cxx_std_17)
    target_link_libraries(test-kv-mixed-io PRIVATE ggml ggml-cpu)
    target_link_options(test-kv-mixed-io PRIVATE
        "-Wl,--wrap=ggml_backend_tensor_get"
        "-Wl,--wrap=ggml_backend_tensor_set"
        "-Wl,--wrap=ggml_backend_tensor_memset")
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-kv-mixed-io RUNTIME)
    endif()
    add_test(NAME test-kv-mixed-io WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-kv-mixed-io>)
    set_property(TEST test-kv-mixed-io PROPERTY LABELS main)
else()
    message(STATUS "Skipping test-kv-mixed-io: requires GNU/Linux --wrap and a linked CPU backend")
endif()
llama_build_and_test(test-prefill-reference.cpp)
llama_build_and_test(test-std-kv-tail-graph.cpp ../src/llama-kv-cache-tail.cpp)
target_include_directories(test-std-kv-tail-graph PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Regression for the FLASH_ATTN_EXT op_params reader (int32 slot vs byte index).
add_executable(test-flash-attn-ext-params test-flash-attn-ext-params.cpp)
target_include_directories(test-flash-attn-ext-params PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-flash-attn-ext-params PRIVATE cxx_std_17)
target_link_libraries(test-flash-attn-ext-params PRIVATE ggml)
add_test(NAME test-flash-attn-ext-params WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-flash-attn-ext-params>)
set_property(TEST test-flash-attn-ext-params PROPERTY LABELS main)

# Pure-host regression: KVarN domain/force-vector fields must not alias LSE pointers.
llama_build_and_test(test-flash-attn-param-layout.cpp LINK ggml)

add_executable(test-kvarn test-kvarn.cpp ../src/llama-kvarn.cpp)
target_include_directories(test-kvarn PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-kvarn PRIVATE cxx_std_17)
target_link_libraries(test-kvarn PRIVATE ggml)
if (LLAMA_TESTS_INSTALL)
    install(TARGETS test-kvarn RUNTIME)
endif()
add_test(NAME test-kvarn WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-kvarn>)
set_property(TEST test-kvarn PROPERTY LABELS main)

add_executable(test-local-split-attn test-local-split-attn.cpp)
target_include_directories(test-local-split-attn PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-local-split-attn PRIVATE cxx_std_17)
target_link_libraries(test-local-split-attn PRIVATE ggml)
add_test(NAME test-local-split-attn WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-local-split-attn>)
set_property(TEST test-local-split-attn PROPERTY LABELS main)

add_executable(test-position-split-merge test-position-split-merge.cpp)
target_include_directories(test-position-split-merge PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-position-split-merge PRIVATE cxx_std_17)
add_test(NAME test-position-split-merge WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-merge>)
set_property(TEST test-position-split-merge PROPERTY LABELS main)

add_executable(test-mask-pack test-mask-pack.cpp)
target_include_directories(test-mask-pack PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-mask-pack PRIVATE cxx_std_17)
add_test(NAME test-mask-pack COMMAND $<TARGET_FILE:test-mask-pack>)
set_property(TEST test-mask-pack PROPERTY LABELS main)

add_executable(test-server-slot-budget test-server-slot-budget.cpp)
target_include_directories(test-server-slot-budget PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_compile_features(test-server-slot-budget PRIVATE cxx_std_17)
add_test(NAME test-server-slot-budget COMMAND $<TARGET_FILE:test-server-slot-budget>)
set_property(TEST test-server-slot-budget PROPERTY LABELS main)

add_executable(test-server-probabilities test-server-probabilities.cpp)
target_include_directories(test-server-probabilities PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-server-probabilities PRIVATE cxx_std_17)
add_test(NAME test-server-probabilities COMMAND $<TARGET_FILE:test-server-probabilities>)
set_property(TEST test-server-probabilities PROPERTY LABELS main)

if (GGML_CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_executable(test-mask-pack-cuda test-mask-pack-cuda.cpp)
    target_include_directories(test-mask-pack-cuda PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-mask-pack-cuda PRIVATE cxx_std_17)
    target_link_libraries(test-mask-pack-cuda PRIVATE ggml ggml-cuda CUDA::cudart)
    add_test(NAME test-mask-pack-cuda COMMAND $<TARGET_FILE:test-mask-pack-cuda>)
    set_property(TEST test-mask-pack-cuda PROPERTY LABELS main)
endif()

add_executable(test-position-split-lse test-position-split-lse.cpp)
target_include_directories(test-position-split-lse PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-position-split-lse PRIVATE cxx_std_17)
target_link_libraries(test-position-split-lse PRIVATE ggml)
add_test(NAME test-position-split-lse WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-lse>)
set_property(TEST test-position-split-lse PROPERTY LABELS main)

add_executable(test-position-split-lse-alloc test-position-split-lse-alloc.cpp)
target_include_directories(test-position-split-lse-alloc PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-position-split-lse-alloc PRIVATE cxx_std_17)
target_link_libraries(test-position-split-lse-alloc PRIVATE ggml)
add_test(NAME test-position-split-lse-alloc WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-lse-alloc>)
set_property(TEST test-position-split-lse-alloc PROPERTY LABELS main)

if (GGML_CUDA)
    add_executable(test-position-split-lse-cu test-position-split-lse-cu.cpp)
    target_include_directories(test-position-split-lse-cu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-position-split-lse-cu PRIVATE cxx_std_17)
    target_link_libraries(test-position-split-lse-cu PRIVATE ggml ggml-cuda)
    add_test(NAME test-position-split-lse-cu WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-lse-cu>)
    set_property(TEST test-position-split-lse-cu PROPERTY LABELS main)
endif()

if (GGML_VULKAN)
    add_executable(test-position-split-lse-vk test-position-split-lse-vk.cpp)
    target_include_directories(test-position-split-lse-vk PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-position-split-lse-vk PRIVATE cxx_std_17)
    target_link_libraries(test-position-split-lse-vk PRIVATE ggml ggml-vulkan)
    add_test(NAME test-position-split-lse-vk WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-lse-vk>)
    set_property(TEST test-position-split-lse-vk PROPERTY LABELS main)

    # The merge-graph, fused-span and real-pair checks require BOTH the
    # Vulkan overflow backend and the CUDA local/merge backend at runtime;
    # they are gated on both so a Vulkan-only build does not register them.
    if (GGML_CUDA)
        add_executable(test-position-split-merge-graph test-position-split-merge-graph.cpp)
        target_include_directories(test-position-split-merge-graph PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
        target_compile_features(test-position-split-merge-graph PRIVATE cxx_std_17)
        target_link_libraries(test-position-split-merge-graph PRIVATE llama ggml ggml-vulkan)
        add_test(NAME test-position-split-merge-graph WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-merge-graph>)
        set_property(TEST test-position-split-merge-graph PROPERTY LABELS main)

        # Phase-2 fused span ("peça (c)"): the GGML_OP_KVARN_SPLIT_FUSED
        # executor (llama_kvarn_split_fused_exec_register) must reproduce the
        # legacy two-range chain for D128/D256 decode within the phase-2 gates.
        add_executable(test-kvarn-split-fused test-kvarn-split-fused.cpp)
        target_include_directories(test-kvarn-split-fused PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
        target_compile_features(test-kvarn-split-fused PRIVATE cxx_std_17)
        target_link_libraries(test-kvarn-split-fused PRIVATE llama ggml ggml-vulkan)
        add_test(NAME test-kvarn-split-fused WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-kvarn-split-fused>)
        set_property(TEST test-kvarn-split-fused PROPERTY LABELS main)

        add_executable(test-position-split-real-pair test-position-split-real-pair.cpp)
        target_include_directories(test-position-split-real-pair PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
        target_compile_features(test-position-split-real-pair PRIVATE cxx_std_17)
        target_link_libraries(test-position-split-real-pair PRIVATE llama ggml ggml-vulkan)
        add_test(NAME test-position-split-real-pair WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-real-pair>)
        set_property(TEST test-position-split-real-pair PROPERTY LABELS main)
    endif()

    add_executable(test-position-split-lse-sched test-position-split-lse-sched.cpp)
    target_include_directories(test-position-split-lse-sched PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-position-split-lse-sched PRIVATE cxx_std_17)
    target_link_libraries(test-position-split-lse-sched PRIVATE ggml ggml-vulkan)
    add_test(NAME test-position-split-lse-sched WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-lse-sched>)
    set_property(TEST test-position-split-lse-sched PROPERTY LABELS main)

    # F5 packed-overflow diagnostic: Q4_0 vs F16 FLASH_ATTN_EXT on Vulkan,
    # equal and padded live extents, O and LSE. Skips cleanly without Vulkan0.
    add_executable(test-fa-q4-view test-fa-q4-view.cpp)
    target_include_directories(test-fa-q4-view PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-fa-q4-view PRIVATE cxx_std_17)
    target_link_libraries(test-fa-q4-view PRIVATE ggml ggml-vulkan)
    add_test(NAME test-fa-q4-view WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-fa-q4-view>)
    set_property(TEST test-fa-q4-view PROPERTY LABELS main)
endif()

add_executable(test-position-split-ubatch test-position-split-ubatch.cpp)
target_include_directories(test-position-split-ubatch PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-position-split-ubatch PRIVATE cxx_std_17)
target_link_libraries(test-position-split-ubatch PRIVATE llama)
add_test(NAME test-position-split-ubatch WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-ubatch>)
set_property(TEST test-position-split-ubatch PROPERTY LABELS main)

# LLAMA_MTP_POSITION_SPLIT=1 phase-1 fallback: the MTP verify batch must never
# cross P; the crossing step decodes the anchor alone. Drives the prepare with
# anchors in [P-n_max, P-1] and asserts the unfixed batch is hard-rejected
# while the fallback batch is accepted unchanged.
add_executable(test-position-split-mtp-fallback test-position-split-mtp-fallback.cpp)
target_include_directories(test-position-split-mtp-fallback PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-position-split-mtp-fallback PRIVATE cxx_std_17)
target_link_libraries(test-position-split-mtp-fallback PRIVATE llama)
add_test(NAME test-position-split-mtp-fallback WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-mtp-fallback>)
set_property(TEST test-position-split-mtp-fallback PROPERTY LABELS main)

add_executable(test-position-split-ranges test-position-split-ranges.cpp)
target_include_directories(test-position-split-ranges PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-position-split-ranges PRIVATE cxx_std_17)
add_test(NAME test-position-split-ranges WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-ranges>)
set_property(TEST test-position-split-ranges PROPERTY LABELS main)

add_executable(test-position-split-mask-memo test-position-split-mask-memo.cpp)
target_include_directories(test-position-split-mask-memo PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-position-split-mask-memo PRIVATE cxx_std_17)
target_link_libraries(test-position-split-mask-memo PRIVATE llama)
add_test(NAME test-position-split-mask-memo WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-mask-memo>)
set_property(TEST test-position-split-mask-memo PROPERTY LABELS main)

add_executable(test-position-split-rollback test-position-split-rollback.cpp)
target_include_directories(test-position-split-rollback PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/common)
target_compile_features(test-position-split-rollback PRIVATE cxx_std_17)
target_link_libraries(test-position-split-rollback PRIVATE llama)
add_test(NAME test-position-split-rollback WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-position-split-rollback>)
set_property(TEST test-position-split-rollback PROPERTY LABELS main)

# Host DAG/state regression for the imported CUDA/RKVA wavefront planner.
add_executable(test-wavefront-pipeline test-wavefront-pipeline.cpp)
target_include_directories(test-wavefront-pipeline PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-wavefront-pipeline PRIVATE cxx_std_17)
target_link_libraries(test-wavefront-pipeline PRIVATE llama ggml)
add_test(NAME test-wavefront-pipeline WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-wavefront-pipeline>)
set_property(TEST test-wavefront-pipeline PROPERTY LABELS main)

# Manual opt-in live GPU/Xbox qualification. Never registered with CTest.
add_executable(test-rkva-wavefront-2x256-live test-rkva-wavefront-2x256-live.cpp)
target_include_directories(test-rkva-wavefront-2x256-live PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-rkva-wavefront-2x256-live PRIVATE cxx_std_17)
target_link_libraries(test-rkva-wavefront-2x256-live PRIVATE llama)

add_executable(test-mask-pack-model-live test-mask-pack-model-live.cpp)
target_include_directories(test-mask-pack-model-live PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-mask-pack-model-live PRIVATE cxx_std_17)
target_link_libraries(test-mask-pack-model-live PRIVATE llama)

# Phase-1 scaffold of the fused position-split span op (CPU-only, no GPU).
add_executable(test-kvarn-split-fused-scaffold test-kvarn-split-fused-scaffold.cpp)
target_include_directories(test-kvarn-split-fused-scaffold PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-kvarn-split-fused-scaffold PRIVATE cxx_std_17)
target_link_libraries(test-kvarn-split-fused-scaffold PRIVATE ggml)
add_test(NAME test-kvarn-split-fused-scaffold WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-kvarn-split-fused-scaffold>)
set_property(TEST test-kvarn-split-fused-scaffold PROPERTY LABELS main)

llama_build_and_test(test-adaptive-dm.cpp)
llama_build_and_test(test-perplexity-plumbing.cpp ARGS ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kvarn-geometry-policy.cpp)
llama_build_and_test(test-vulkan-kvarn-policy.cpp)
llama_build_and_test(test-cuda-fattn-route-policy.cpp ARGS ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-cuda-fattn-vec-policy.cpp ARGS ${PROJECT_SOURCE_DIR})
if (TARGET ggml-cuda AND NOT BUILD_SHARED_LIBS)
    target_link_libraries(test-cuda-fattn-vec-policy PRIVATE ggml-cuda)
    target_compile_definitions(test-cuda-fattn-vec-policy PRIVATE TEST_CUDA_COMPILED_PAIRS)
    if (GGML_CUDA_FA_ALL_QUANTS)
        target_compile_definitions(test-cuda-fattn-vec-policy PRIVATE TEST_CUDA_ALL_PAIRS)
    endif()
endif()
add_executable(test-cuda-pool-allocation-plan test-cuda-pool-allocation-plan.cpp)
target_compile_features(test-cuda-pool-allocation-plan PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(test-cuda-pool-allocation-plan PRIVATE /UNDEBUG)
else()
    target_compile_options(test-cuda-pool-allocation-plan PRIVATE -UNDEBUG)
endif()
add_test(NAME test-cuda-pool-allocation-plan COMMAND $<TARGET_FILE:test-cuda-pool-allocation-plan>)
set_property(TEST test-cuda-pool-allocation-plan PROPERTY LABELS main)
llama_build_and_test(test-cuda-zero-dim-gemm.cpp ARGS ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/ggml-cuda.cu)
llama_build_and_test(test-cpu-out-prod.cpp)
llama_build_and_test(test-cpu-fattn-support.cpp)

# The tests subdirectory is configured before tools/server, so server-context
# is not a CMake target yet at this point.  Match test-chat above and gate on
# the build option instead; the target is resolved when the full project is
# generated.
if (LLAMA_BUILD_SERVER)
    llama_build_and_test(test-f5-per-token-timing.cpp)
    target_include_directories(test-f5-per-token-timing PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-f5-per-token-timing PRIVATE server-context)

    llama_build_and_test(test-server-loop-guard.cpp)
    target_include_directories(test-server-loop-guard PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-loop-guard PRIVATE server-context)

    llama_build_and_test(test-server-loop-guard-response.cpp)
    target_include_directories(test-server-loop-guard-response PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-loop-guard-response PRIVATE server-context)

    llama_build_and_test(test-server-prompt-checkpoint.cpp)
    target_include_directories(test-server-prompt-checkpoint PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-prompt-checkpoint PRIVATE server-context cpp-httplib)

    # input-marking-aware prompt tokenization (prompt_parts) regression tests;
    # needs a vocab-only GGUF (the qwen2 vocab provides the control special
    # tokens the tests rely on) and the GPT-OSS chat template
    llama_build_and_test(
        test-prompt-parts.cpp
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS
            ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf
            ${PROJECT_SOURCE_DIR}/models/templates/openai-gpt-oss-120b.jinja
    )
    target_include_directories(test-prompt-parts PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-prompt-parts PRIVATE server-context)
endif()
# Upstream model-resolution coverage serves repositories through cpp-httplib.
llama_build_and_test(test-server-gpu-power.cpp ${PROJECT_SOURCE_DIR}/tools/server/server-gpu-power.cpp)
target_include_directories(test-server-gpu-power PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(test-server-gpu-power PRIVATE ${CMAKE_DL_LIBS})
llama_build_and_test(test-remote-attn-range.cpp)
if (MSVC)
    target_compile_options(test-remote-attn-range PRIVATE /UNDEBUG)
else()
    target_compile_options(test-remote-attn-range PRIVATE -UNDEBUG)
endif()
llama_build_and_test(test-native-companion-isolation.cpp)
if (UNIX)
    add_test(NAME test-rkva-owner-free COMMAND ${CMAKE_COMMAND} -E env
        CUDA_VISIBLE_DEVICES=-1 GGML_RKVA_OWNER_FREE_TEST_ONLY=1 $<TARGET_FILE:test-remote-attn-range>)
    set_tests_properties(test-rkva-owner-free PROPERTIES LABELS main TIMEOUT 30)
    add_test(NAME test-rkva-legacy-conflict-modern COMMAND ${CMAKE_COMMAND} -E env
        CUDA_VISIBLE_DEVICES=-1 GGML_RKVA_LEGACY_CONFLICT_TEST_ONLY=modern $<TARGET_FILE:test-remote-attn-range>)
    add_test(NAME test-rkva-legacy-conflict-legacy COMMAND ${CMAKE_COMMAND} -E env
        CUDA_VISIBLE_DEVICES=-1 GGML_RKVA_LEGACY_CONFLICT_TEST_ONLY=legacy $<TARGET_FILE:test-remote-attn-range>)
    add_test(NAME test-rkva-legacy-conflict-stage COMMAND ${CMAKE_COMMAND} -E env
        CUDA_VISIBLE_DEVICES=-1 GGML_RKVA_LEGACY_CONFLICT_TEST_ONLY=stage $<TARGET_FILE:test-remote-attn-range>)
    set_tests_properties(test-rkva-legacy-conflict-modern test-rkva-legacy-conflict-legacy test-rkva-legacy-conflict-stage PROPERTIES LABELS main TIMEOUT 30)
    add_test(NAME test-rkva-tcp-prefetch COMMAND ${CMAKE_COMMAND} -E env
        GGML_RKVA_TCP_PREFETCH_TEST_ONLY=1 $<TARGET_FILE:test-remote-attn-range>)
    set_tests_properties(test-rkva-tcp-prefetch PROPERTIES LABELS main TIMEOUT 120)
    add_test(NAME test-rkva-turboquant-nc-loopback COMMAND ${CMAKE_COMMAND} -E env
        GGML_RKVA_TQNC_TEST_ONLY=1 $<TARGET_FILE:test-remote-attn-range>)
    set_tests_properties(test-rkva-turboquant-nc-loopback PROPERTIES LABELS main TIMEOUT 30)
    add_test(NAME test-rkva-native-rows-e4-loopback COMMAND ${CMAKE_COMMAND} -E env
        GGML_RKVA_NATIVE_ROWS_E4_TEST_ONLY=1 $<TARGET_FILE:test-remote-attn-range>)
    set_tests_properties(test-rkva-native-rows-e4-loopback PROPERTIES LABELS main TIMEOUT 120)
    add_test(NAME test-rkva-e4m3-loopback COMMAND ${CMAKE_COMMAND} -E env
        GGML_RKVA_E4_TEST_ONLY=1 $<TARGET_FILE:test-remote-attn-range>)
    set_tests_properties(test-rkva-e4m3-loopback PROPERTIES LABELS main TIMEOUT 30)
endif()
add_executable(test-rkva-native-e4-cpu ${PROJECT_SOURCE_DIR}/tools/xbox/tests/rkva_native_e4_cpu.cpp)
target_compile_features(test-rkva-native-e4-cpu PRIVATE cxx_std_17)
target_include_directories(test-rkva-native-e4-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn)
add_test(NAME test-rkva-native-e4-cpu COMMAND test-rkva-native-e4-cpu)
set_tests_properties(test-rkva-native-e4-cpu PROPERTIES LABELS main TIMEOUT 30)
add_executable(test-rkva-e4m3-cpu ${PROJECT_SOURCE_DIR}/tools/xbox/tests/rkva_e4m3_cpu.cpp)
target_compile_features(test-rkva-e4m3-cpu PRIVATE cxx_std_17)
add_test(NAME test-rkva-e4m3-cpu COMMAND test-rkva-e4m3-cpu)
set_tests_properties(test-rkva-e4m3-cpu PROPERTIES LABELS main TIMEOUT 30)
add_executable(test-rkva-e4m3-policy-cpu ${PROJECT_SOURCE_DIR}/tools/xbox/tests/rkva_e4m3_policy_cpu.cpp)
target_compile_features(test-rkva-e4m3-policy-cpu PRIVATE cxx_std_17)
target_include_directories(test-rkva-e4m3-policy-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn)
add_test(NAME test-rkva-e4m3-policy-cpu COMMAND test-rkva-e4m3-policy-cpu)
set_tests_properties(test-rkva-e4m3-policy-cpu PROPERTIES LABELS main TIMEOUT 30)
add_executable(test-rkva-kvarn-bulk-cpu ${PROJECT_SOURCE_DIR}/tools/xbox/tests/rkva_kvarn_bulk_cpu.cpp)
target_compile_features(test-rkva-kvarn-bulk-cpu PRIVATE cxx_std_17)
target_include_directories(test-rkva-kvarn-bulk-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn)
add_test(NAME test-rkva-kvarn-bulk-cpu COMMAND test-rkva-kvarn-bulk-cpu)
set_tests_properties(test-rkva-kvarn-bulk-cpu PROPERTIES LABELS main TIMEOUT 30)
add_executable(test-rkva-turboquant-nc-cpu ${PROJECT_SOURCE_DIR}/tools/xbox/tests/test_rkva_turboquant_nc_cpu.cpp)
target_compile_definitions(test-rkva-turboquant-nc-cpu PRIVATE RKVA_TQNC_USE_GGML_FP16)
target_include_directories(test-rkva-turboquant-nc-cpu PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva)
target_link_libraries(test-rkva-turboquant-nc-cpu PRIVATE ggml)
add_test(NAME test-rkva-turboquant-nc-cpu COMMAND test-rkva-turboquant-nc-cpu)
set_tests_properties(test-rkva-turboquant-nc-cpu PROPERTIES LABELS main TIMEOUT 30)
if (Python3_Interpreter_FOUND AND BUILD_SHARED_LIBS)
    add_test(NAME test-turboquant-nc-cpu-oracle COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/test-turboquant-nc.py $<TARGET_FILE:ggml>)
    add_test(NAME test-turboquant-nc-shader-math COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tools/xbox/tests/test_turboquant_nc_shader_math.py $<TARGET_FILE:ggml>)
    set_tests_properties(test-turboquant-nc-cpu-oracle test-turboquant-nc-shader-math
        PROPERTIES LABELS main TIMEOUT 30 SKIP_RETURN_CODE 77
        ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1;PYTHONDONTWRITEBYTECODE=1")
endif()
llama_build_and_test(test-kv-prefix-lineage.cpp)
llama_build_and_test(test-hybrid-rpc-prefix-state.cpp)
target_sources(test-hybrid-rpc-prefix-state PRIVATE test-seq-cp-c-abi.c)
# The fixture still asserts the pre-a4699400e SWA/tail expectations (it builds again after the
# constructor port, but requires_state_for_partial_restore() is false with the current config).
# Re-enable once its cache configuration is rebuilt against the current hybrid memory API.
set_tests_properties(test-hybrid-rpc-prefix-state PROPERTIES DISABLED TRUE)
if (UNIX)
    llama_build_and_test(test-native-companion-rewind-integration.cpp)
    target_sources(test-native-companion-rewind-integration PRIVATE test-seq-cp-c-abi.c)
    set_tests_properties(test-native-companion-rewind-integration PROPERTIES
        ENVIRONMENT "CUDA_VISIBLE_DEVICES=;GGML_VK_VISIBLE_DEVICES=")
endif()
llama_build_and_test(test-rkva-kvarn-producer.cpp)
llama_build_and_test(test-rkva-native-state.cpp)
target_include_directories(test-rkva-native-state PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn)
llama_build_and_test(test-rkva-native-snapshot.cpp)
target_include_directories(test-rkva-native-snapshot PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn)
add_executable(test-server-legacy-slot-classifier test-server-legacy-slot-classifier.cpp
    ${PROJECT_SOURCE_DIR}/vendor/hash/xxhash/xxhash.c)
add_test(NAME test-server-legacy-slot-classifier COMMAND test-server-legacy-slot-classifier)
set_property(TEST test-server-legacy-slot-classifier PROPERTY LABELS main)
add_executable(test-rkva-native-store test-rkva-native-store.cpp)
target_include_directories(test-rkva-native-store PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn)
add_test(NAME test-rkva-native-store COMMAND test-rkva-native-store)
set_property(TEST test-rkva-native-store PROPERTY LABELS main)
add_executable(test-server-slot-path-collision test-server-slot-path-collision.cpp)
add_test(NAME test-server-slot-path-collision COMMAND test-server-slot-path-collision)
set_property(TEST test-server-slot-path-collision PROPERTY LABELS main)
llama_build_and_test(test-native-save-file.cpp)
target_include_directories(test-native-save-file PRIVATE
    ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-server-native-slot.cpp)
llama_build_and_test(test-rkva-stage-queue.cpp)
target_include_directories(test-server-native-slot PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/server
    ${PROJECT_SOURCE_DIR}/ggml/include)
llama_build_and_test(test-server-native-refs.cpp)
target_include_directories(test-server-native-refs PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(test-server-native-refs PRIVATE server-context)
if (UNIX)
    llama_build_and_test(test-server-snapshot-retention.cpp)
endif()
llama_build_and_test(test-rkva-kvarn-gpu-producer.cpp)
llama_build_and_test(test-rkva-q8-gpu-producer.cpp)
llama_build_and_test(test-rkva-q4-gpu-producer.cpp)
llama_build_and_test(test-rkva-kvarn-record-storage.cpp)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
llama_build_and_test(test-kv-tail-copy-transaction.cpp)
target_include_directories(test-kv-tail-copy-transaction PRIVATE ${PROJECT_SOURCE_DIR}/src)
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

# Bee backend coverage uses the canonical cache-type registry from common/arg.cpp.
llama_build(test-backend-ops.cpp LINK llama-common Threads::Threads)
llama_build(test-mmq-gate-up.cpp LINK ggml)
target_include_directories(test-mmq-gate-up PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-turboquant-nc.cpp LINK ggml)
target_include_directories(test-turboquant-nc PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
if (TARGET ggml-cpu)
    add_executable(test-recurrent-zero test-recurrent-zero.cpp)
    target_include_directories(test-recurrent-zero PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-recurrent-zero PRIVATE ggml ggml-cpu)
    add_test(NAME test-recurrent-zero COMMAND test-recurrent-zero)
endif()
if (GGML_CUDA)
    add_executable(test-recurrent-zero-cuda test-recurrent-zero.cpp)
    target_include_directories(test-recurrent-zero-cuda PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_definitions(test-recurrent-zero-cuda PRIVATE TEST_RECURRENT_ZERO_CUDA)
    target_link_libraries(test-recurrent-zero-cuda PRIVATE ggml ggml-cuda)
    add_test(NAME test-recurrent-zero-cuda COMMAND test-recurrent-zero-cuda)
    set_tests_properties(test-recurrent-zero-cuda PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
    if (TARGET test-turboquant-nc-cuda)
        add_test(NAME test-turboquant-nc-cuda COMMAND test-turboquant-nc-cuda)
        set_tests_properties(test-turboquant-nc-cuda PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_executable(test-turboquant-nc-transaction test-turboquant-nc-transaction.cpp)
    target_include_directories(test-turboquant-nc-transaction PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-turboquant-nc-transaction PRIVATE ggml ggml-cuda CUDA::cudart)
    add_test(NAME test-turboquant-nc-transaction COMMAND test-turboquant-nc-transaction)
    set_tests_properties(test-turboquant-nc-transaction PROPERTIES
        ENVIRONMENT "GGML_CUDA_GRAPH_MIN_STABLE_CALLS=1;GGML_CUDA_GRAPH_DEBUG=1" SKIP_RETURN_CODE 77)
    # Requires an explicit Qwen35 model path; built but not run by ordinary ctest.
    add_executable(test-turboquant-nc-model-rollback test-turboquant-nc-model-rollback.cpp)
    target_link_libraries(test-turboquant-nc-model-rollback PRIVATE llama ggml)
    # Explicit Qwen35 model/GPU fixture; not part of ordinary ctest.
    add_executable(test-custom-tail-model test-custom-tail-model.cpp)
    target_link_libraries(test-custom-tail-model PRIVATE llama ggml)
endif()

llama_build_and_test(test-backend-tensor.cpp LINK ggml)

if (GGML_CUDA)
    llama_build_and_test(test-dflash-compact-greedy.cpp LINK ggml)
    set_tests_properties(test-dflash-compact-greedy PROPERTIES SKIP_RETURN_CODE 77)
endif()
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

# Test for state restore with fragmented KV cache
# Requires a model, uses same args pattern as test-thread-safety
# TODO: run on all dummy models
llama_build_and_test(test-state-restore-fragmented.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-state-restore-fragmented PROPERTIES FIXTURES_REQUIRED test-download-model)

# Test state save/load functionality (single-model mode)
# NOTE: the llama-fork reworked this test to build-only + llama_test with
# --models/--context-lifecycle (see above), so the Bee single-model run is
# registered as an additional named test on the same target.
llama_test(test-save-load-state NAME test-save-load-state-model LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-save-load-state-model PROPERTIES FIXTURES_REQUIRED test-download-model)
llama_test(test-save-load-state LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-save-load-state PROPERTIES FIXTURES_REQUIRED test-download-model)

# QuantFactory packages the Apache-2.0 SmolLM2 base model at a pinned revision.
# Its 64-element attention heads are compatible with standard q4_0 KV tails.
set(TAIL_MODEL_NAME "SmolLM2-135M.Q4_0.gguf")
set(TAIL_MODEL_DEST "${CMAKE_BINARY_DIR}/kv-tail-fixtures/${TAIL_MODEL_NAME}")
set(TAIL_MODEL_URL "https://huggingface.co/QuantFactory/SmolLM2-135M-GGUF/resolve/cccdc4886cdd3ff1c4caedb20148dcbf6b547904/SmolLM2-135M.Q4_0.gguf?download=true")
set(TAIL_MODEL_HASH "SHA256=6f96e054a48f8fcdb5814abc1203ca12c0f9cce2791ca9a5153caad8c3b5479b")
add_test(NAME test-download-tail-model COMMAND ${CMAKE_COMMAND}
    -DDEST=${TAIL_MODEL_DEST}
    -DNAME=${TAIL_MODEL_NAME}
    -DHASH=${TAIL_MODEL_HASH}
    -DURL=${TAIL_MODEL_URL}
    -P ${CMAKE_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-tail-model PROPERTIES FIXTURES_SETUP test-download-tail-model)
add_test(NAME test-save-load-state-tail COMMAND test-save-load-state
    -m "${TAIL_MODEL_DEST}"
    --kv-tail-tokens 128
    --cache-type-k q4_0
    --cache-type-v q4_0
)
set_tests_properties(test-save-load-state-tail PROPERTIES
    LABELS "model"
    FIXTURES_REQUIRED test-download-tail-model
)
if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-saw-int4-codec.cpp LINK ggml)
llama_build_and_test(test-ptq1_0-element-map.cpp)
llama_build_and_test(test-ptq1_0-cuda-dot.cpp)
endif()

if (GGML_EXL3)
    # EXL3 decode self-test, kept next to the decoder under ggml/exl3
    llama_build_and_test(${PROJECT_SOURCE_DIR}/ggml/exl3/test_exl3.c NAME test-exl3 LINK ggml vendor::hash)
    target_include_directories(test-exl3 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/exl3 ${PROJECT_SOURCE_DIR}/vendor)
    # EXL3 model directory importer, common/exl3-dir.cpp
    llama_build_and_test(test-exl3-dir.cpp LINK llama-common vendor::hash)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")

        llama_build_and_test(test-hf-stream-vram.cpp LABEL main LINK llama llama-common cpp-httplib)
        target_include_directories(test-hf-stream-vram PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common)
        if (GGML_EXL3)
            target_compile_definitions(test-hf-stream-vram PRIVATE TEST_HF_STREAM_EXL3)
        endif()
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Check the internal quantization ABI with the C compiler, not only C++/CUDA.
    add_executable(test-prism-quants test-prism-quants.c)
    target_include_directories(test-prism-quants PRIVATE ../ggml/src)
    target_link_libraries(test-prism-quants PRIVATE ggml)
    llama_test(test-prism-quants)

    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

add_executable(test-ggml-op-coverage test-ggml-op-coverage.cpp)
target_include_directories(test-ggml-op-coverage PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
target_link_libraries(test-ggml-op-coverage PRIVATE ggml)
add_test(NAME test-ggml-op-coverage COMMAND $<TARGET_FILE:test-ggml-op-coverage>)
set_property(TEST test-ggml-op-coverage PROPERTY LABELS main)

llama_build_and_test(test-kv-mixed-handoff.cpp)
target_include_directories(test-kv-mixed-handoff PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)

llama_build_and_test(test-fit-mixed-kv.cpp)
target_include_directories(test-fit-mixed-kv PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Destination-intactness for a REFUSED restore, through the real server restore
# path (server_prompt_cache::restore) and the real transactional PURE->split
# import. Links server-context so the code under test is the production code.
llama_build_and_test(test-kv-mixed-destination-intact.cpp)
target_link_libraries(test-kv-mixed-destination-intact PRIVATE server-context)
target_include_directories(test-kv-mixed-destination-intact PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-kv-mixed-destination-intact PROPERTIES ENVIRONMENT "F4_TEST_GPU=1")

llama_build_and_test(test-prompt-cache-native-layout.cpp)

# CPU contract fixture for the two-ubatch N256 lookahead. No model/GPU/Xbox.
llama_build_and_test(test-n256-lookahead-contract.cpp)

if (GGML_CUDA AND TARGET ggml-cuda)
    find_package(CUDAToolkit REQUIRED)
    add_executable(test-remote-attn-cuda test-remote-attn-cuda.cpp)
    target_include_directories(test-remote-attn-cuda PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-remote-attn-cuda PRIVATE cxx_std_17)
    target_link_libraries(test-remote-attn-cuda PRIVATE ggml ggml-cuda CUDA::cudart)
    add_test(NAME test-remote-attn-cuda COMMAND $<TARGET_FILE:test-remote-attn-cuda>)
    set_tests_properties(test-remote-attn-cuda PROPERTIES LABELS main SKIP_RETURN_CODE 77)
    add_test(NAME test-remote-attn-cuda-scratch-pressure COMMAND $<TARGET_FILE:test-remote-attn-cuda>)
    set_tests_properties(test-remote-attn-cuda-scratch-pressure PROPERTIES
        LABELS "cuda;vram-pressure" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120
        ENVIRONMENT "GGML_RKVA_TEST_SCRATCH_PRESSURE_ONLY=1")
endif()

# CPU prototype: N256 lookahead executor/scheduler (no model/GPU/Xbox/RPC).
llama_build_and_test(test-n256-lookahead-executor.cpp)

# CUDA-graph VRAM headroom guard: pure decision helper, no CUDA runtime needed.
# The guard may skip its per-submission cudaMemGetInfo() only when the cached
# sample still proves the same decision; this pins that contract.
add_executable(test-cuda-graph-guard test-cuda-graph-guard.cpp)
target_include_directories(test-cuda-graph-guard PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_compile_features(test-cuda-graph-guard PRIVATE cxx_std_17)
add_test(NAME test-cuda-graph-guard COMMAND $<TARGET_FILE:test-cuda-graph-guard>)
set_property(TEST test-cuda-graph-guard PROPERTY LABELS main)

# Admission configuration is tested without a CUDA device or runtime.
add_executable(test-cuda-graph-policy test-cuda-graph-policy.cpp)
target_include_directories(test-cuda-graph-policy PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-cuda-graph-policy PRIVATE cxx_std_17)
add_test(NAME test-cuda-graph-policy COMMAND $<TARGET_FILE:test-cuda-graph-policy>)
set_property(TEST test-cuda-graph-policy PROPERTY LABELS main)

add_executable(test-server-direct-disk-policy test-server-direct-disk-policy.cpp)
target_include_directories(test-server-direct-disk-policy PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_compile_features(test-server-direct-disk-policy PRIVATE cxx_std_17)
add_test(NAME test-server-direct-disk-policy COMMAND $<TARGET_FILE:test-server-direct-disk-policy>)
set_property(TEST test-server-direct-disk-policy PROPERTY LABELS main)
add_executable(test-server-prefix-checkpoint-policy test-server-prefix-checkpoint-policy.cpp)
target_include_directories(test-server-prefix-checkpoint-policy PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_compile_features(test-server-prefix-checkpoint-policy PRIVATE cxx_std_17)
add_test(NAME test-server-prefix-checkpoint-policy COMMAND $<TARGET_FILE:test-server-prefix-checkpoint-policy>)

# RKVA managed snapshot lifecycle core (Phase 2), default OFF. No server, RPC,
# capability or GC path is wired; these targets are isolated CPU-only tests.
if (RKVA_MANAGED_SNAPSHOT_PHASE2)
    find_package(Threads REQUIRED)
    add_library(rkva-managed-phase2 STATIC
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-managed-registry.cpp
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-managed-store-authority.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-host-journal.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-managed-orchestrator.cpp
        ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva/rkva-managed-object-v3.cpp)
    target_compile_features(rkva-managed-phase2 PUBLIC cxx_std_17)
    target_compile_definitions(rkva-managed-phase2 PUBLIC RKVA_MANAGED_SNAPSHOT_PHASE2)
    target_include_directories(rkva-managed-phase2 PUBLIC
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva)
    target_link_libraries(rkva-managed-phase2 PUBLIC Threads::Threads)

    add_executable(test-rkva-managed-orchestrator test-rkva-managed-orchestrator.cpp)
    target_link_libraries(test-rkva-managed-orchestrator PRIVATE rkva-managed-phase2)
    add_test(NAME test-rkva-managed-orchestrator COMMAND $<TARGET_FILE:test-rkva-managed-orchestrator>)
    set_property(TEST test-rkva-managed-orchestrator PROPERTY LABELS main)

    add_executable(test-rkva-managed-store-lease test-rkva-managed-store-lease.cpp)
    target_link_libraries(test-rkva-managed-store-lease PRIVATE rkva-managed-phase2)
    add_test(NAME test-rkva-managed-store-lease COMMAND $<TARGET_FILE:test-rkva-managed-store-lease>)
    set_property(TEST test-rkva-managed-store-lease PROPERTY LABELS main)

    add_executable(test-rkva-managed-object-v3-phase2 test-rkva-managed-object-v3-phase2.cpp)
    target_link_libraries(test-rkva-managed-object-v3-phase2 PRIVATE rkva-managed-phase2)
    add_test(NAME test-rkva-managed-object-v3-phase2 COMMAND $<TARGET_FILE:test-rkva-managed-object-v3-phase2>)
    set_property(TEST test-rkva-managed-object-v3-phase2 PROPERTY LABELS main)

    # Test-only durable sync/rename/staging fault injector. The macro is
    # defined for this target only; no production target sees the header.
    add_executable(test-rkva-durable-fault test-rkva-durable-fault.cpp)
    target_compile_definitions(test-rkva-durable-fault PRIVATE RKVA_DURABLE_FAULT_TESTING)
    target_link_libraries(test-rkva-durable-fault PRIVATE rkva-managed-phase2)
    add_test(NAME test-rkva-durable-fault COMMAND $<TARGET_FILE:test-rkva-durable-fault>)
    set_property(TEST test-rkva-durable-fault PROPERTY LABELS main)

    # Test-only staging body of the v3 writer. The .inc is compiled ONLY here;
    # the production writer keeps its unconditional fail-closed refusal.
    add_executable(test-rkva-managed-object-v3-staging
        test-rkva-managed-object-v3-staging.cpp)
    target_compile_definitions(test-rkva-managed-object-v3-staging
        PRIVATE RKVA_DURABLE_FAULT_TESTING
                RKVA_DURABLE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    target_link_libraries(test-rkva-managed-object-v3-staging
        PRIVATE rkva-managed-phase2)
    add_test(NAME test-rkva-managed-object-v3-staging
        COMMAND $<TARGET_FILE:test-rkva-managed-object-v3-staging>)
    set_property(TEST test-rkva-managed-object-v3-staging PROPERTY LABELS main)

    # Windows/UWP durable backend skeleton under the experimental guard plus a
    # POSIX reference contract test. The Windows body is not executed on Linux.
    add_executable(test-rkva-managed-object-v3-platform
        test-rkva-managed-object-v3-platform.cpp
        ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva/rkva-managed-object-v3-windows.cpp)
    target_compile_definitions(test-rkva-managed-object-v3-platform
        PRIVATE RKVA_MANAGED_V3_WINDOWS_EXPERIMENTAL_TEST
                RKVA_PLATFORM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    target_link_libraries(test-rkva-managed-object-v3-platform
        PRIVATE rkva-managed-phase2)
    add_test(NAME test-rkva-managed-object-v3-platform
        COMMAND $<TARGET_FILE:test-rkva-managed-object-v3-platform>)
    set_property(TEST test-rkva-managed-object-v3-platform PROPERTY LABELS main)

    add_executable(test-rkva-v3-quota test-rkva-v3-quota.cpp)
    target_link_libraries(test-rkva-v3-quota PRIVATE rkva-managed-phase2)
    add_test(NAME test-rkva-v3-quota COMMAND $<TARGET_FILE:test-rkva-v3-quota>)
    set_property(TEST test-rkva-v3-quota PROPERTY LABELS main)

    add_executable(test-rkva-managed-phase2-gate test-rkva-managed-phase2-gate.cpp)
    target_include_directories(test-rkva-managed-phase2-gate PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_compile_definitions(test-rkva-managed-phase2-gate PRIVATE RKVA_MANAGED_SNAPSHOT_PHASE2)
    add_test(NAME test-rkva-managed-phase2-gate COMMAND $<TARGET_FILE:test-rkva-managed-phase2-gate>)
    set_property(TEST test-rkva-managed-phase2-gate PROPERTY LABELS main)

    # Preserved preflight from the source branch. It consumes two externally
    # qualified snapshot files, so it is built but never registered in CTest:
    # there is no fixture in the tree and no synthetic substitute.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_package(OpenSSL QUIET)
        if (OpenSSL_FOUND)
            add_executable(test-rkva-native-orchestrator-preflight
                test-rkva-native-orchestrator-preflight.cpp
                ${PROJECT_SOURCE_DIR}/tools/rkva-native-key-inspect/native-key-inspect.cpp
                ${PROJECT_SOURCE_DIR}/src/llama-kv-mixed-state.cpp)
            target_compile_features(test-rkva-native-orchestrator-preflight PRIVATE cxx_std_17)
            target_include_directories(test-rkva-native-orchestrator-preflight PRIVATE
                ${PROJECT_SOURCE_DIR}/src
                ${PROJECT_SOURCE_DIR}/include
                ${PROJECT_SOURCE_DIR}/ggml/include)
            target_link_libraries(test-rkva-native-orchestrator-preflight PRIVATE
                rkva-managed-phase2 OpenSSL::Crypto)
        endif()
    endif()
endif()

# Phase 3 PREPARE/COMMIT/receipt core. Default OFF. This static library is
# test-only scaffolding: the test hooks (RKVA_HOST_JOURNAL_TESTING and
# RKVA_ANCHORED_SQLITE_TESTING) are compiled in because there is no production
# call site and no shipped consumer in this tree. The managed `apply` path
# remains fail-closed; see docs/rkva-managed-snapshot-phase3.md.
if (RKVA_MANAGED_SNAPSHOT_PHASE3)
    find_package(Threads REQUIRED)
    if (WIN32)
        set(RKVA_PHASE3_SQLITE winsqlite3)
    else()
        find_package(SQLite3 REQUIRED)
        set(RKVA_PHASE3_SQLITE SQLite3::SQLite3)
    endif()
    add_library(rkva-managed-phase3 STATIC
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-managed-registry.cpp
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-managed-store-authority.cpp
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-anchored-sqlite.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-host-journal.cpp)
    target_compile_features(rkva-managed-phase3 PUBLIC cxx_std_17)
    target_compile_definitions(rkva-managed-phase3 PUBLIC
        RKVA_MANAGED_SNAPSHOT_PHASE3
        RKVA_HOST_JOURNAL_TESTING
        RKVA_ANCHORED_SQLITE_TESTING)
    target_include_directories(rkva-managed-phase3 PUBLIC
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva)
    target_link_libraries(rkva-managed-phase3 PUBLIC Threads::Threads ${RKVA_PHASE3_SQLITE})

    add_executable(test-rkva-host-journal test-rkva-host-journal.cpp)
    target_link_libraries(test-rkva-host-journal PRIVATE rkva-managed-phase3)
    add_test(NAME test-rkva-host-journal COMMAND $<TARGET_FILE:test-rkva-host-journal>)
    set_property(TEST test-rkva-host-journal PROPERTY LABELS main)

    add_executable(test-rkva-managed-auth test-rkva-managed-auth.cpp)
    target_link_libraries(test-rkva-managed-auth PRIVATE rkva-managed-phase3)
    add_test(NAME test-rkva-managed-auth COMMAND $<TARGET_FILE:test-rkva-managed-auth>)
    set_property(TEST test-rkva-managed-auth PROPERTY LABELS main)

    add_executable(test-rkva-reconcile-gate test-rkva-reconcile-gate.cpp)
    target_link_libraries(test-rkva-reconcile-gate PRIVATE rkva-managed-phase3)
    add_test(NAME test-rkva-reconcile-gate COMMAND $<TARGET_FILE:test-rkva-reconcile-gate>)
    set_property(TEST test-rkva-reconcile-gate PROPERTY LABELS main)

    add_executable(test-rkva-anchored-sqlite-receipt test-rkva-anchored-sqlite-receipt.cpp)
    target_link_libraries(test-rkva-anchored-sqlite-receipt PRIVATE rkva-managed-phase3)
    add_test(NAME test-rkva-anchored-sqlite-receipt COMMAND $<TARGET_FILE:test-rkva-anchored-sqlite-receipt>)
    set_property(TEST test-rkva-anchored-sqlite-receipt PROPERTY LABELS main)

    add_executable(test-rkva-managed-phase3-gate test-rkva-managed-phase3-gate.cpp)
    target_include_directories(test-rkva-managed-phase3-gate PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_compile_definitions(test-rkva-managed-phase3-gate PRIVATE RKVA_MANAGED_SNAPSHOT_PHASE3)
    add_test(NAME test-rkva-managed-phase3-gate COMMAND $<TARGET_FILE:test-rkva-managed-phase3-gate>)
    set_property(TEST test-rkva-managed-phase3-gate PROPERTY LABELS main)
endif()

# Phase 4 framing/ATTEST/peer-identity layer. Default OFF. The single v3
# authenticated frame is the only negotiated managed contract; the older E2E
# v2 codec and the transactional-peer/SQLite adapter are not wired. There is
# no listener call site and no capability advertisement, so this library is
# test-only scaffolding behind the RKVA_MANAGED_SNAPSHOT_PHASE4 gate. See
# docs/rkva-managed-snapshot-phase4.md.
if (RKVA_MANAGED_SNAPSHOT_PHASE4)
    find_package(Threads REQUIRED)
    add_library(rkva-managed-phase4 STATIC
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-host-journal.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-host-v3-error.cpp)
    target_compile_features(rkva-managed-phase4 PUBLIC cxx_std_17)
    target_compile_definitions(rkva-managed-phase4 PUBLIC
        RKVA_MANAGED_SNAPSHOT_PHASE4
        RKVA_HOST_JOURNAL_TESTING)
    target_include_directories(rkva-managed-phase4 PUBLIC
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva)
    target_link_libraries(rkva-managed-phase4 PUBLIC Threads::Threads)

    add_executable(test-rkva-managed-framing-v3 test-rkva-managed-framing-v3.cpp)
    target_link_libraries(test-rkva-managed-framing-v3 PRIVATE rkva-managed-phase4)
    add_test(NAME test-rkva-managed-framing-v3 COMMAND $<TARGET_FILE:test-rkva-managed-framing-v3>)
    set_property(TEST test-rkva-managed-framing-v3 PROPERTY LABELS main)

    add_executable(test-rkva-prepare-v3 test-rkva-prepare-v3.cpp)
    target_link_libraries(test-rkva-prepare-v3 PRIVATE rkva-managed-phase4)
    add_test(NAME test-rkva-prepare-v3 COMMAND $<TARGET_FILE:test-rkva-prepare-v3>)
    set_property(TEST test-rkva-prepare-v3 PROPERTY LABELS main)

    add_executable(test-rkva-resident-attestation test-rkva-resident-attestation.cpp)
    target_link_libraries(test-rkva-resident-attestation PRIVATE rkva-managed-phase4)
    add_test(NAME test-rkva-resident-attestation COMMAND $<TARGET_FILE:test-rkva-resident-attestation>)
    set_property(TEST test-rkva-resident-attestation PROPERTY LABELS main)

    add_executable(test-rkva-host-v3-nonce test-rkva-host-v3-nonce.cpp)
    target_link_libraries(test-rkva-host-v3-nonce PRIVATE rkva-managed-phase4)
    add_test(NAME test-rkva-host-v3-nonce COMMAND $<TARGET_FILE:test-rkva-host-v3-nonce>)
    set_property(TEST test-rkva-host-v3-nonce PROPERTY LABELS main)

    add_executable(test-rkva-managed-phase4-gate test-rkva-managed-phase4-gate.cpp)
    target_include_directories(test-rkva-managed-phase4-gate PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_compile_definitions(test-rkva-managed-phase4-gate PRIVATE RKVA_MANAGED_SNAPSHOT_PHASE4)
    add_test(NAME test-rkva-managed-phase4-gate COMMAND $<TARGET_FILE:test-rkva-managed-phase4-gate>)
    set_property(TEST test-rkva-managed-phase4-gate PROPERTY LABELS main)

    add_executable(test-rkva-managed-phase4-negotiation test-rkva-managed-phase4-negotiation.cpp)
    target_link_libraries(test-rkva-managed-phase4-negotiation PRIVATE rkva-managed-phase4)
    add_test(NAME test-rkva-managed-phase4-negotiation COMMAND $<TARGET_FILE:test-rkva-managed-phase4-negotiation>)
    set_property(TEST test-rkva-managed-phase4-negotiation PROPERTY LABELS main)

    # Concrete store-authority composition (lease + SQLite + fail-closed v3
    # object). Linux only and independent of the framing library: it proves the
    # single-authority gap that keeps publication disabled. The standalone
    # equivalent lives in tools/rkva-managed-store-authority/.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_package(SQLite3 REQUIRED)
        add_executable(test-rkva-managed-store-authority test-rkva-managed-store-authority.cpp
            ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-managed-store-authority.cpp
            ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-anchored-sqlite.cpp
            ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva/rkva-managed-object-v3.cpp)
        target_compile_features(test-rkva-managed-store-authority PRIVATE cxx_std_17)
        target_include_directories(test-rkva-managed-store-authority PRIVATE
            ${PROJECT_SOURCE_DIR}/ggml/include
            ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn
            ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva)
        target_link_libraries(test-rkva-managed-store-authority PRIVATE SQLite3::SQLite3 Threads::Threads)
        add_test(NAME test-rkva-managed-store-authority COMMAND $<TARGET_FILE:test-rkva-managed-store-authority>)
        set_property(TEST test-rkva-managed-store-authority PROPERTY LABELS main)
    endif()
endif()

# Blocker 7 peer identity store and certificate pin. Default OFF. The portable
# core and the Windows/AppContainer backend are isolated: no server, UWP,
# listener or credential path includes them, and every entry point additionally
# requires RKVA_PEER_IDENTITY_STORE=1 at run time. The test library compiles the
# same core with test-only backends; it is never linked into a production
# target. See docs/rkva-peer-identity-store.md.
if (RKVA_PEER_IDENTITY_STORE)
    set(RKVA_PEER_IDENTITY_SOURCES
        ${PROJECT_SOURCE_DIR}/tools/rkva-peer-identity/rkva-peer-identity-core.cpp)
    if (WIN32)
        list(APPEND RKVA_PEER_IDENTITY_SOURCES
            ${PROJECT_SOURCE_DIR}/tools/rkva-peer-identity/rkva-peer-identity-win32.cpp)
    endif()

    add_library(rkva-peer-identity STATIC ${RKVA_PEER_IDENTITY_SOURCES})
    target_compile_features(rkva-peer-identity PUBLIC cxx_std_17)
    target_compile_definitions(rkva-peer-identity PUBLIC RKVA_PEER_IDENTITY_STORE)
    target_include_directories(rkva-peer-identity PUBLIC
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn
        ${PROJECT_SOURCE_DIR}/vendor)
    if (WIN32)
        target_link_libraries(rkva-peer-identity PUBLIC advapi32 crypt32 bcrypt)
    endif()

    add_library(rkva-peer-identity-testing STATIC
        ${RKVA_PEER_IDENTITY_SOURCES}
        ${PROJECT_SOURCE_DIR}/tools/rkva-peer-identity/rkva-peer-identity-test-store.cpp)
    target_compile_features(rkva-peer-identity-testing PUBLIC cxx_std_17)
    target_compile_definitions(rkva-peer-identity-testing PUBLIC
        RKVA_PEER_IDENTITY_STORE
        RKVA_PEER_IDENTITY_TESTING)
    target_include_directories(rkva-peer-identity-testing PUBLIC
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn
        ${PROJECT_SOURCE_DIR}/vendor)
    if (WIN32)
        target_link_libraries(rkva-peer-identity-testing PUBLIC advapi32 crypt32 bcrypt)
    endif()

    add_executable(test-rkva-peer-identity test-rkva-peer-identity.cpp)
    target_link_libraries(test-rkva-peer-identity PRIVATE rkva-peer-identity-testing)
    add_test(NAME test-rkva-peer-identity COMMAND $<TARGET_FILE:test-rkva-peer-identity>)
    set_property(TEST test-rkva-peer-identity PROPERTY LABELS main)
endif()

# Phase 5 activation composition. Default OFF and requires Phase 4. This static
# library is test-only scaffolding: both managed "TESTING" hooks are compiled in
# because there is no production call site, no listener and no shipping consumer
# in this tree. Nothing is advertised and the successful reply still fails
# closed without an independent pin/metadata/durability proof. See
# docs/rkva-managed-snapshot-activation.md.
if (RKVA_MANAGED_SNAPSHOT_ACTIVATION)
    if (NOT RKVA_MANAGED_SNAPSHOT_PHASE4)
        message(FATAL_ERROR "RKVA_MANAGED_SNAPSHOT_ACTIVATION requires RKVA_MANAGED_SNAPSHOT_PHASE4=ON")
    endif()
    find_package(Threads REQUIRED)
    if (WIN32)
        set(RKVA_ACTIVATION_SQLITE winsqlite3)
    else()
        find_package(SQLite3 REQUIRED)
        set(RKVA_ACTIVATION_SQLITE SQLite3::SQLite3)
    endif()
    add_library(rkva-managed-activation STATIC
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-managed-registry.cpp
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-managed-store-authority.cpp
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn/rkva-anchored-sqlite.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-host-journal.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-managed-orchestrator.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-managed-authority.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-host-v3-success.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-rkva-session-authority.cpp
        ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva/rkva-managed-object-v3.cpp)
    target_compile_features(rkva-managed-activation PUBLIC cxx_std_17)
    target_compile_definitions(rkva-managed-activation PUBLIC
        RKVA_MANAGED_SNAPSHOT_ACTIVATION
        RKVA_HOST_JOURNAL_TESTING
        RKVA_ANCHORED_SQLITE_TESTING)
    target_include_directories(rkva-managed-activation PUBLIC
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva)
    target_link_libraries(rkva-managed-activation PUBLIC Threads::Threads ${RKVA_ACTIVATION_SQLITE})

    add_executable(test-rkva-managed-activation-gate test-rkva-managed-activation-gate.cpp)
    target_include_directories(test-rkva-managed-activation-gate PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_compile_definitions(test-rkva-managed-activation-gate PRIVATE RKVA_MANAGED_SNAPSHOT_ACTIVATION)
    add_test(NAME test-rkva-managed-activation-gate COMMAND $<TARGET_FILE:test-rkva-managed-activation-gate>)
    set_property(TEST test-rkva-managed-activation-gate PROPERTY LABELS main)

    add_executable(test-rkva-managed-authority test-rkva-managed-authority.cpp)
    target_link_libraries(test-rkva-managed-authority PRIVATE rkva-managed-activation)
    add_test(NAME test-rkva-managed-authority COMMAND $<TARGET_FILE:test-rkva-managed-authority>)
    set_property(TEST test-rkva-managed-authority PROPERTY LABELS main)

    add_executable(test-rkva-host-v3-success test-rkva-host-v3-success.cpp)
    target_link_libraries(test-rkva-host-v3-success PRIVATE rkva-managed-activation)
    add_test(NAME test-rkva-host-v3-success COMMAND $<TARGET_FILE:test-rkva-host-v3-success>)
    set_property(TEST test-rkva-host-v3-success PROPERTY LABELS main)

    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(test-rkva-session-authority test-rkva-session-authority.cpp)
        target_link_libraries(test-rkva-session-authority PRIVATE rkva-managed-activation)
        add_test(NAME test-rkva-session-authority COMMAND $<TARGET_FILE:test-rkva-session-authority>)
        set_property(TEST test-rkva-session-authority PROPERTY LABELS main)
    endif()
endif()

# Test-only console qualification probe core. CPU only: no UWP, D3D12, engine,
# network or console. The guard-on target compiles the action into the
# autopilot contract; the guard-off target proves a default build cannot reach
# it. Neither target advertises a managed capability or opens the v3 writer.
add_executable(test-rkva-qual-probe-cpu
    ${PROJECT_SOURCE_DIR}/tools/xbox/tests/rkva_qual_probe_cpu.cpp
    ${PROJECT_SOURCE_DIR}/tools/xbox/src/bridge/autopilot.cpp)
target_include_directories(test-rkva-qual-probe-cpu PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/xbox/include
    ${PROJECT_SOURCE_DIR}/tools/xbox/uwp
    ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn
    ${PROJECT_SOURCE_DIR}/vendor)
target_compile_features(test-rkva-qual-probe-cpu PRIVATE cxx_std_17)
target_compile_definitions(test-rkva-qual-probe-cpu PRIVATE XLLAMA_QUAL_PROBE)
add_test(NAME test-rkva-qual-probe-cpu COMMAND $<TARGET_FILE:test-rkva-qual-probe-cpu>)
set_property(TEST test-rkva-qual-probe-cpu PROPERTY LABELS main)

add_executable(test-rkva-qual-probe-guard-off
    ${PROJECT_SOURCE_DIR}/tools/xbox/tests/rkva_qual_probe_guard_off_cpu.cpp
    ${PROJECT_SOURCE_DIR}/tools/xbox/src/bridge/autopilot.cpp)
target_include_directories(test-rkva-qual-probe-guard-off PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/xbox/include
    ${PROJECT_SOURCE_DIR}/tools/xbox/uwp
    ${PROJECT_SOURCE_DIR}/tools/xbox/uwp/rkva
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-remote-attn)
target_compile_features(test-rkva-qual-probe-guard-off PRIVATE cxx_std_17)
add_test(NAME test-rkva-qual-probe-guard-off COMMAND $<TARGET_FILE:test-rkva-qual-probe-guard-off>)
set_property(TEST test-rkva-qual-probe-guard-off PROPERTY LABELS main)

# Native Q4_1/IQ4_NL CPU format contracts (no GPU qualification).
llama_build_and_test(test-rkva-low4.cpp)
# Host oracle and mocked transaction tests; not CUDA execution.
llama_build_and_test(test-rkva-low4-native-reference.cpp)
llama_build_and_test(test-rkva-low4-gpu-producer.cpp)
set_tests_properties(test-rkva-low4-gpu-producer PROPERTIES SKIP_RETURN_CODE 77)
if (NOT MSVC)
    target_compile_options(test-rkva-low4-native-reference PRIVATE -ffp-contract=off)
endif()

if (NOT WIN32)
    add_test(NAME test-rkva-low4-loopback COMMAND ${CMAKE_COMMAND} -E env
        GGML_RKVA_LOW4_TEST_ONLY=1 $<TARGET_FILE:test-remote-attn-range>)
endif()

add_test(NAME test-rkva-low4-state COMMAND ${CMAKE_COMMAND} -E env
    GGML_LOW4_STATE_TEST_ONLY=1 $<TARGET_FILE:test-kv-mixed-state>)

llama_build_and_test(test-strata-opt.cpp LINK ggml LABEL main)

add_executable(test-qk-sinq-numeric test-qk-sinq-numeric.cpp)
target_include_directories(test-qk-sinq-numeric PRIVATE ../src)
target_compile_features(test-qk-sinq-numeric PRIVATE cxx_std_17)
target_link_libraries(test-qk-sinq-numeric PRIVATE llama-sinq-optimizer)
file(GLOB QK_SINQ_FIXTURES "${CMAKE_CURRENT_SOURCE_DIR}/sinq-reference/fixtures/*.pre.bin")
list(LENGTH QK_SINQ_FIXTURES QK_SINQ_FIXTURE_COUNT)
if (NOT QK_SINQ_FIXTURE_COUNT EQUAL 36)
    message(FATAL_ERROR "Expected all 36 locked Q_K SINQ normalization fixtures, found ${QK_SINQ_FIXTURE_COUNT}")
endif()
add_test(NAME test-qk-sinq-numeric COMMAND test-qk-sinq-numeric ${QK_SINQ_FIXTURES})

add_executable(test-sinq-activation test-sinq-activation.cpp)
target_compile_features(test-sinq-activation PRIVATE cxx_std_17)
target_link_libraries(test-sinq-activation PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-activation COMMAND test-sinq-activation)

# Offline HF/native parity uses a tiny locally initialized Qwen3.5, never a downloaded model.
if (GGML_CPU)
    llama_build(test-sinq-activation-parity.cpp LINK llama ggml)
    if (Python3_Interpreter_FOUND)
        add_test(NAME test-sinq-activation-parity COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/test-sinq-activation-parity.py
            --runner $<TARGET_FILE:test-sinq-activation-parity>
            --output ${CMAKE_CURRENT_BINARY_DIR}/sinq-activation-parity
            --storage-smoke)
        set_tests_properties(test-sinq-activation-parity PROPERTIES
            SKIP_RETURN_CODE 77 LABELS "python behavior cpu"
            ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    endif()
endif()

add_executable(test-sinq-parameters test-sinq-parameters.cpp)
target_include_directories(test-sinq-parameters PRIVATE ../src ../vendor/nlohmann)
target_compile_features(test-sinq-parameters PRIVATE cxx_std_17)
target_link_libraries(test-sinq-parameters PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-parameters COMMAND test-sinq-parameters)

add_executable(test-sinq-encoding test-sinq-encoding.cpp)
target_include_directories(test-sinq-encoding PRIVATE ../src)
target_compile_features(test-sinq-encoding PRIVATE cxx_std_17)
target_link_libraries(test-sinq-encoding PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-encoding COMMAND test-sinq-encoding)

add_executable(test-qk-sinq-model test-qk-sinq-model.cpp)
target_compile_features(test-qk-sinq-model PRIVATE cxx_std_17)
target_include_directories(test-qk-sinq-model PRIVATE ../src ../vendor/nlohmann)
target_link_libraries(test-qk-sinq-model PRIVATE llama ggml llama-sinq-optimizer)
add_test(NAME test-qk-sinq-model COMMAND test-qk-sinq-model ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-fixtures)

# Uses the real model split callback, which is not exported by Windows DLLs.
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    add_executable(test-qk-sinq-tensor-split test-qk-sinq-tensor-split.cpp)
    target_include_directories(test-qk-sinq-tensor-split PRIVATE ../src ../ggml/src)
    target_compile_features(test-qk-sinq-tensor-split PRIVATE cxx_std_17)
    target_link_libraries(test-qk-sinq-tensor-split PRIVATE llama ggml)
    add_test(NAME test-qk-sinq-tensor-split COMMAND test-qk-sinq-tensor-split)
    if (GGML_CUDA)
        add_test(NAME test-qk-sinq-tensor-split-cuda COMMAND test-qk-sinq-tensor-split cuda)
        # Compare sharding math with an unsplit F32 oracle, without the optional
        # lossy BF16 communication round-trip used by default CUDA AllReduce.
        set_tests_properties(test-qk-sinq-tensor-split-cuda PROPERTIES SKIP_RETURN_CODE 77 LABELS cuda
            ENVIRONMENT "GGML_CUDA_AR_BF16_THRESHOLD=0")
    endif()
endif()

add_executable(test-qk-sinq-graph test-qk-sinq-graph.cpp)
target_include_directories(test-qk-sinq-graph PRIVATE ../src)
target_compile_features(test-qk-sinq-graph PRIVATE cxx_std_17)
target_link_libraries(test-qk-sinq-graph PRIVATE llama)
add_test(NAME test-qk-sinq-graph COMMAND test-qk-sinq-graph)
add_executable(test-qk-sinq-backend test-qk-sinq-backend.cpp)
target_include_directories(test-qk-sinq-backend PRIVATE ../src ../ggml/src)
target_compile_features(test-qk-sinq-backend PRIVATE cxx_std_17)
target_link_libraries(test-qk-sinq-backend PRIVATE llama-sinq-optimizer)
add_test(NAME test-qk-sinq-cpu COMMAND test-qk-sinq-backend CPU)
if (GGML_CUDA)
    add_test(NAME test-qk-sinq-cuda COMMAND test-qk-sinq-backend CUDA0)
    # CUDA0 is logical: inherit the caller's physical-device visibility mask.
endif()

function(add_qk_sinq_gpu_tests backend registry)
    add_test(NAME test-qk-sinq-${backend} COMMAND test-qk-sinq-backend ${registry})
    add_test(NAME test-qk-sinq-model-${backend} COMMAND test-qk-sinq-model --offload
        ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-${backend}-fixtures ${registry})
    set_tests_properties(test-qk-sinq-${backend} test-qk-sinq-model-${backend}
        PROPERTIES SKIP_RETURN_CODE 77 LABELS ${backend})
endfunction()
if (GGML_HIP)
    add_qk_sinq_gpu_tests(hip ROCm)
endif()
if (GGML_VULKAN)
    add_qk_sinq_gpu_tests(vulkan Vulkan)
endif()
if (GGML_METAL)
    add_qk_sinq_gpu_tests(metal MTL)
endif()

if (Python3_Interpreter_FOUND)
    add_test(NAME test-sinq-reference-identity COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/test-sinq-reference-identity.py)
    set_tests_properties(test-sinq-reference-identity PROPERTIES SKIP_RETURN_CODE 77
        LABELS "python behavior cpu" ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    if (LLAMA_BUILD_COMMON AND LLAMA_BUILD_TOOLS)
        set_tests_properties(test-qk-sinq-model PROPERTIES FIXTURES_SETUP sinq-synthetic-source)
        add_test(NAME test-sinq-direct-config-e2e COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/test-sinq-direct-config-e2e.py
            --source ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-fixtures/source.gguf
            --quantize $<TARGET_FILE:llama-quantize>)
        set_tests_properties(test-sinq-direct-config-e2e PROPERTIES FIXTURES_REQUIRED sinq-synthetic-source SKIP_RETURN_CODE 77)
    endif()
    add_test(NAME test-sinq-exporter COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-sinq-exporter.py)
    set_tests_properties(test-sinq-exporter PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    add_test(NAME test-qk-sinq-python-storage
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${PROJECT_SOURCE_DIR}/gguf-py/tests -p test_qk_sinq.py)
    set_tests_properties(test-qk-sinq-python-storage PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
endif()
