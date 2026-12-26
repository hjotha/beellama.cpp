#!/usr/bin/env python3
import re
from pathlib import Path

src = (Path(__file__).resolve().parents[1] / "ggml/src/ggml-backend-meta.cpp").read_text(encoding="utf-8")
match = re.search(r"constexpr size_t compute_headroom = (\d+);", src)
assert match and int(match.group(1)) >= 32, (
    "meta rotating contexts need 32x view headroom; 16x is exhausted by "
    "tensor-parallel speculative decode before the first prompt"
)
assert "constexpr size_t compute_headroom_min = 256;" in src, "small meta buffers must retain the upstream minimum"
assert "std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead() + ggml_tensor_overhead()" in src, (
    "rotating tensor containers must reserve compute views plus alignment headroom"
)
reset = src.index("projection.ctx.reset(ggml_init(params));")
graphs = src[reset:src.index("projection.cgraphs_aux.resize(", reset)]
assert re.search(
    r"for \(size_t i = 0; i < projection\.max_subgraphs; i\+\+\) \{\s*"
    r"bcj\.cgraphs\[i\]\.cgraph_main = ggml_new_graph_custom\(\s*projection\.ctx\.get\(\),",
    graphs,
), (
    "resetting the meta graph context must recreate every reserved main-graph slot; "
    "otherwise a later topology can reactivate a pointer freed by ctx.reset"
)
print("meta compute context headroom and graph-slot lifetime invariants OK")
