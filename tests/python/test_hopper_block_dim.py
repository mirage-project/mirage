"""Hopper block-size and consumer-warpgroup tests.

sm90 uses a 128-thread producer and a 128-thread consumer warpgroup, so the
transpiler needs a 256-thread block. Ampere uses one 128-thread block.
"""

import json

import mirage as mi
import pytest
import torch
from mirage.core import cy_to_json, search

M, K, N = 8, 128, 128
CG_K, CG_N = 256, 256


def _build_gated_mlp():
    graph = mi.new_kernel_graph()
    X = graph.new_input(dims=(M, K), dtype=mi.float16)
    W1 = graph.new_input(dims=(K, N), dtype=mi.float16)
    W2 = graph.new_input(dims=(K, N), dtype=mi.float16)
    O1 = graph.matmul(X, W1)
    O2 = graph.matmul(X, W2)
    O = graph.mul(graph.silu(O1), O2)
    graph.mark_output(O)
    return graph


def _build_gated_mlp_tb(block):
    graph = mi.new_kernel_graph()
    X = graph.new_input(dims=(M, CG_K), dtype=mi.float16)
    W1 = graph.new_input(dims=(CG_K, CG_N), dtype=mi.float16)
    W2 = graph.new_input(dims=(CG_K, CG_N), dtype=mi.float16)
    tb = mi.new_threadblock_graph((32, 1, 1), (block, 1, 1), 32, 64)
    tX = tb.new_input(dtensor=X, input_map=(-1, -1, -1), forloop_dim=1)
    tW1 = tb.new_input(dtensor=W1, input_map=(1, -1, -1), forloop_dim=0)
    tW2 = tb.new_input(dtensor=W2, input_map=(1, -1, -1), forloop_dim=0)
    tO = tb.mul(tb.silu(tb.forloop_accum(tb.matmul(tX, tW1))),
                tb.forloop_accum(tb.matmul(tX, tW2)))
    tb.new_output(stensor=tO, output_map=(1, -1, -1))
    O = graph.customized([X, W1, W2], tb)
    graph.mark_output(O[0], (CG_N, 1))
    return graph


def _block_dims(obj, out):
    if isinstance(obj, dict):
        if "block_dim" in obj:
            b = obj["block_dim"]
            out.add((b["x"], b["y"], b["z"]))
        for v in obj.values():
            _block_dims(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _block_dims(v, out)


@pytest.mark.parametrize(
    "target_cc,expected", [(90, 256), (80, 128)]
)
def test_search_block_dim_matches_arch(target_cc, expected, tmp_path):
    graph = _build_gated_mlp()
    graphs = search(
        graph.cygraph,
        backend="cuda",
        previous_checkpoint=str(tmp_path / "checkpoint.json"),
        verbose=False,
        default_config="mlp",
        is_formal_verified=False,
        target_cc=target_cc,
        franges=[4],
    )
    assert graphs, "search produced no mugraphs"
    for i, cygraph in enumerate(graphs):
        path = tmp_path / f"mugraph_{i}.json"
        cy_to_json(cygraph, str(path))
        dims = set()
        _block_dims(json.loads(path.read_text()), dims)
        assert dims == {(expected, 1, 1)}, (
            f"target_cc={target_cc}: mugraph {i} explored block dims {dims}, "
            f"expected {(expected, 1, 1)}"
        )


def test_hopper_codegen_guards_producer_warpgroup():
    graph = _build_gated_mlp_tb(block=256)
    result = mi.generate_cuda_program(
        graph.cygraph,
        target_cc=90,
        input_strides=[[CG_K, 1], [CG_N, 1], [CG_N, 1]],
        num_warp_groups=2,
        pipeline_stages=2,
    )
    code = result["code"]
    assert code, "codegen failed"
    assert "__launch_bounds__(256)" in code
    # NUM_THREADS is the consumer-warpgroup size, not the block size.
    assert "static constexpr int NUM_THREADS = 128;" in code
    # The producer warpgroup must not run the consumer body.
    assert "if (warpgroup_id == 1)" in code
    assert "if (warpgroup_id < 1) {" in code
    assert code.count("{") == code.count("}")


def test_config_error_never_reaches_nvcc(monkeypatch):
    # 128-thread block with a forloop is a Hopper config error.
    graph = _build_gated_mlp_tb(block=128)
    kg = mi.KNGraph(graph.cygraph)
    inputs = [
        torch.empty((M, CG_K), dtype=torch.float16),
        torch.empty((CG_K, CG_N), dtype=torch.float16),
        torch.empty((CG_K, CG_N), dtype=torch.float16),
    ]

    def _nvcc_not_allowed(*args, **kwargs):
        raise AssertionError("nvcc must not be invoked for a config error")

    monkeypatch.setattr(mi.kernel, "get_cc_cmd", _nvcc_not_allowed)
    result = kg.compile(
        inputs=inputs, target_cc=90, num_warp_groups=2, pipeline_stages=2
    )
    assert result is None
    assert not kg.valid_kernels()
    assert "config" in kg.get_error_message()
