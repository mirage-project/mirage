"""StaticMegakernel: a PersistentKernel whose graph is built into one generated kernel with a static per-SM task schedule
(compiler.py -> static_schedule.py), instead of MPK's runtime.

Its layers (one graph node each, as MPK's layers) keep what compiler.py and the code generator need about the node: its slices,
its changeable grid axes, and what its task type's kernel template reads and writes, declared here, inside the layer, not by the
caller: its output buffer (in this GPU's memory, or in the cross-GPU exchange region), scratch buffers, graph tensors it reads by
pointer, tensor maps, counters. Each buffer gets a buffer slot (an index into G::buf), each tensor map a map slot (an index into
Maps::m); the generated host code (static_megakernel/host.cuh) allocates or binds them, the task function reads them by slot
(its StaticNode, StaticBufSlots and StaticMapSlots template arguments). The kernel templates are in
include/mirage/static_megakernel/: core.cuh (the layer state, the kernel's start and end), host.cuh, tasks/<name>.cuh (one task
type each: its body and run_<name>). Each layer adds its node with a default grid (no K split); compiler.compile_plan regrids
to the plan. The sizes come from the graph: each layer reads them from its tensors and puts those its kernel template needs in
the node's params; the kernel-wide ones (tokens per step, GPUs) are the StaticMegakernel's (tokens, num_gpus), which the
generated layer defines (config.cuh).
"""
import math
import os
import struct

import torch

from ..core import *
from ..kernel import TBGraph
from .persistent_kernel import PersistentKernel

# the kernel's limits (config.cuh MAX_BUFS, MAX_MAPS, NODE_COUNTER_LINES, SMAX = the ring's stages; core.cuh Combine)
MAX_BUFS, MAX_MAPS, NODE_COUNTER_LINES, RING_STAGES = 24, 32, 16, 5   # RING_STAGES: T <= 16's (ring_stages)


def ring_stages(tokens: int, stages: int = None) -> int:
    """The GEMM weight ring's stages (config.cuh SMAX) at T tokens: 5, 4 at T = 32, 3 at T = 64 (the activation's T x 256 B
    a stage; room for moe_experts' shared tables). stages: the stages that a graph sets (StaticMegakernel.ring_stages), for a
    layer whose largest task needs more (GLM-5.3's sparse_mla at T = 32: 5). The generated layer then defines
    STATIC_RING_STAGES."""
    return stages or (5 if tokens <= 16 else 4 if tokens == 32 else 3)
COMBINE = {"slots": 0, "add": 1, "store": 2, "store_bf16": 3}
SF_CHUNK = 512   # one MX scale chunk (config.cuh): 128 rows x 4 B
MAX_SUM_PARTS = 14   # the most K parts sum_send adds (tasks/sum_send.cuh)
HC_MIX_STRIDE = 32   # floats per (part, token) of hc_post_mix's mixes
MOE_SPLIT_SLOTS = 32   # the expert slots of scaled_moe_experts' split mode (tasks/scaled_moe_experts.cuh)
MOE_PROF_WORDS = 384   # int64 words per SM of scaled_moe_experts' profile (tasks/scaled_moe_experts.cuh)
# DSA constants (dsa_common.cuh, tasks/dsa_index_topk.cuh):
#   DSA_TOPK_BINS        the bins of a token histogram of the index scores (TOPK_BINS)
#   DSA_TOPK_REC         the ints of a chunk record of the top-k count node (TOPK_REC)
#   DSA_TOPK_CH          the positions of a top-k chunk (TOPK_CH)
#   DSA_INDEX_KEY_BYTES  the bytes of one key in the index cache: 128 e4m3 values and 4 scale bytes (index_page_bytes)
DSA_TOPK_BINS, DSA_TOPK_REC, DSA_TOPK_CH, DSA_INDEX_KEY_BYTES = 4096, 19, 1024, 132


def zq_bytes(tokens: int, width: int) -> int:
    """tasks/sum_quant_send.cuh zq_bytes: z_q [tokens][width] e4m3, then its scale chunks (one per 128 columns)."""
    return tokens * width + width // 128 * SF_CHUNK


def zq32_bytes(tokens: int, width: int) -> int:
    """tasks/group_quant.cuh zq32_bytes: z_q [tokens][width] e4m3, then its fp32 scales [width / 128][tokens]."""
    return tokens * width + (width // 128) * tokens * 4

GPT_OSS_ATTENTION_UNITS_PER_SM = 1   # gpt_oss_attention_split: about this many units (request, split) an SM


def gpt_oss_attention_units_per_sm() -> int:
    """GPT_OSS_ATTENTION_UNITS_PER_SM, or GPTOSS_ATTN_UNITS (an experiment: more, smaller units balance the SMs' unequal
    bandwidth; the parts buffer is sized by the same value)."""
    return int(os.environ.get("GPTOSS_ATTN_UNITS", GPT_OSS_ATTENTION_UNITS_PER_SM))


def gpt_oss_attention_max_splits(num_sms: int, requests: int) -> int:
    """The most splits gpt_oss_attention_split gives all requests together (P; tasks/gpt_oss_attention_split.cuh
    gpt_oss_decode_split: at least one a request)."""
    return gpt_oss_attention_units_per_sm() * num_sms + requests


def gpt_oss_attention_parts_size(requests: int, num_q_heads: int, head_dim: int, num_sms: int) -> int:
    """fp32 elements of a split attention's parts buffer: the splits' outputs [P, Q x D], then their log2-sum-exps
    [P, Q], then the requests' first splits [R + 1] (int)."""
    return gpt_oss_attention_max_splits(num_sms, requests) * num_q_heads * (head_dim + 1) + requests + 1


def sm100_flags() -> list[str]:
    """nvcc flags and include paths for Blackwell static tasks."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    return ["-std=c++20", "--expt-relaxed-constexpr", "-DMPK_TARGET_CC=100", "-DMIRAGE_GRACE_BLACKWELL", "-DMPK_ENABLE_TMA",
            "-DMIRAGE_BACKEND_USE_CUDA", "-lineinfo", f"-I{root}/include/mirage/persistent_kernel",
            f"-I{root}/deps/cutlass/include", f"-I{root}/deps/cutlass/tools/util/include"]


def float_bits(v: float) -> int:
    """An fp32 value as the int of its bits (a param; the kernel template reads it with __int_as_float)."""
    return struct.unpack("<i", struct.pack("<f", v))[0]


class StaticMegakernel(PersistentKernel):

    def __init__(self, num_gpus: int = 1, num_sms: int = None, target_cc: int = None):
        """num_gpus: the GPUs the layer is divided over (a rows-split node's GPUs, an exchange buffer's slots; config.cuh GPUS).
        num_sms: the SMs of one GPU, one task list each (config.cuh NSM); None: the current device's.
        target_cc: the architecture to build for (100); None: the current device's (another one: compile_static
        build_only, a build on a machine without that GPU).
        PersistentKernel.__init__ takes MPK's serving configuration (mode, workers, schedulers, batch limits, paging, meta
        tensors); the static path reads none of it (no runtime scheduler: every SM runs its own task list), so it gets MPK's
        defaults, with test_mode allocating the meta tensors it checks."""
        super().__init__(**PersistentKernel.get_default_init_parameters(), test_mode=True)
        self.num_gpus = num_gpus
        self.num_sms = num_sms
        if target_cc is not None:
            self.target_cc = target_cc
        self.tokens = None        # tokens per step: the first dimension of the layers' token-major tensors (_tokens; config.cuh T)
        self._static_nodes = {}   # graph index -> what compiler.py needs about a node (_add_node)
        self._bufs = []           # G::buf slot -> {"kind": out | exchange | scratch | tensor, ...} (_add_node, _scratch, _tensor_slot)
        self._maps = []           # Maps::m slot -> (kind, source, dims) (_map)
        self._prefetch = []       # the weights kernel_begin prefetches into L2 (l2_prefetch_weights): (tensor, bytes)
        self._counter_lines = 0   # counter lines given out (_add_node)

    def _num_sms(self):
        if self.num_sms is None:
            self.num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        return self.num_sms

    def _tokens(self, n: int) -> int:
        """Tokens per step: the first layer's tensors set it, every other layer's must agree. Returns it."""
        if self.tokens is None:
            self.tokens = n
        if n != self.tokens:
            raise ValueError(f"a layer's tensors have {n} tokens, the graph's earlier layers {self.tokens}")
        return n

    def _dtypes(self, layer: str, **tensors) -> None:
        """tensors: argument name = (tensor, dtype). Raises unless each tensor has the dtype the task type's kernel reads or writes
        it as."""
        for name, (t, want) in tensors.items():
            if t.dtype not in (want if isinstance(want, tuple) else (want,)):
                raise ValueError(f"{layer}: {name} is {t.dtype}, its kernel uses {want}")

    def _add_node(self, name: str, grid_dim: tuple, block_dim: tuple, tensors: list, input_maps: list, params: list,
                  changeable_grid_dims: dict = None, rows_split_over_gpus: bool = False, one_task_per_sm: bool = False,
                  concurrent_along_axis: int = None, cluster_pair_params: list = None, out_buffer=None, exchange: bool = False,
                  counters: int = 0, buf_slots: tuple = (), map_slots: tuple = (), dry: bool = False,
                  cost_inputs: tuple = (), out_tensor=None):
        """Add one node, as MPK's layers do (customized + register_task), and keep for compiler.py what the graph does not hold:
          input_maps              input_maps[i] = which dimension of tensors[i] each grid axis cuts (MPK's input_map,
                                  TBGraph.new_input: (1, -1, -1) = grid x cuts dim 1); a task's slices follow from the input
                                  maps and the grid, for any grid. The compiler gets the dependencies from these slices. A
                                  task must not wait at run time for a task outside them. If it does, a plan that
                                  passes check_deadlock_free can hang
          changeable_grid_dims    {grid axis: unit or (unit, min units, max units[, length])}: the grid axes the compiler may
                                  change; one task gets a whole number of units of each dimension that axis cuts (gemm_tile:
                                  {1: 128}, K in whole 128-column pieces), optionally between min and max units; length: what
                                  the axis splits when no input map uses it (sparse_mla over pool ids: its index slots); the
                                  other axes keep grid_dim
          rows_split_over_gpus    grid axis x is divided among the GPUs: each GPU computes its part, in blocks of grid_dim's x
                                  whatever the grid becomes (compiler.owned_positions)
          one_task_per_sm         grid x = the number of SMs; task x runs on SM x (the plan puts it in SM x's list)
          concurrent_along_axis   tasks that differ only in this grid axis exchange data while they run: they must run at the
                                  same time, on different SMs
          cluster_pair_params     when such a group has 2 tasks, the compiler may put them on the 2 CTAs of one cluster (CTAs 2k,
                                  2k + 1; the kernel then launched in clusters of 2) and give the node these params (the task body
                                  that swaps through shared memory); compiler.compile_plan decides
          out_buffer              the node's output lives in a buffer slot (G::buf; StaticNode::buf): a function node -> (bytes,
                                  reset byte before each launch or -1, re-armed by its reader), evaluated with the node's grid
                                  when the layer is built (host_slot_args); its consumers read it through the slot. Re-armed by
                                  its reader: the one task that reads each value writes 0xFF back after use (REARM), so a
                                  STATIC_RESET_IN_KERNEL host fills it only once
          out_tensor              the output the buffer stands for (its name to the host; default the first output)
          exchange                the output buffer is in the cross-GPU exchange region (every GPU's copy at the same offset,
                                  two sets; written with multicast stores): the data a task sends to every GPU
          counters                the node's counters (u32; the first is StaticNode::counter; one 128-B line per 32, since
                                  counters in one line contend): its tasks count there, its consumers wait on them
          buf_slots               the buffer slots (G::buf) the task function reads besides its inputs' (StaticBufSlots), in the
                                  order its kernel template reads them: _scratch, _tensor_slot or another node's buffer
          map_slots               the map slots (Maps::m) the task function reads (StaticMapSlots), in that order: _map
          dry                     the task type has a dry pass (run_<name> takes `warm`; static_schedule.case_code)
          cost_inputs             the inputs whose producer's grid changes the task's time (topk_route: the router's K parts, which
                                  it adds); their producers' grids are part of its cost key (search.cost_key), the others not"""
        from .static_schedule import THREADS
        if tuple(block_dim) != (THREADS, 1, 1):   # one kernel for every node: its CTAs have THREADS threads (the warp roles)
            raise ValueError(f"{name}: block_dim {tuple(block_dim)}; every task runs on the kernel's ({THREADS}, 1, 1) threads")
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        for t, m in zip(tensors, input_maps):
            tb_graph.new_input(t, m, -1, True)
        self.kn_graph.customized(tensors, tb_graph)
        self.kn_graph.register_task(tb_graph, name, params)
        idx = self.kn_graph.get_num_operators() - 1
        for b in self._bufs:   # the scratch buffers the layer method made for this node (_scratch, before this call)
            if b["kind"] == "scratch" and "node" not in b:
                b["node"] = idx
        buf = -1
        if out_buffer is not None:
            buf = self._new_buf({"kind": "exchange" if exchange else "out", "node": idx, "fill": out_buffer,
                                 "tensor": out_tensor})
        counter = -1
        if counters:
            lines = (counters + 31) // 32
            ml = getattr(self, "max_counter_lines", NODE_COUNTER_LINES)   # a graph may raise it (the generated layer then defines STATIC_NODE_COUNTER_LINES)
            assert self._counter_lines + lines <= ml, f"more than {ml} counter lines (StaticMegakernel.max_counter_lines, config.cuh NODE_COUNTER_LINES)"
            counter = 32 * self._counter_lines; self._counter_lines += lines
        self._static_nodes[idx] = dict(
            name=name, input_maps=list(input_maps), changeable_grid_dims=dict(changeable_grid_dims or {}),
            rows_split_over_gpus=rows_split_over_gpus, gpu_split_blocks=grid_dim[0], one_task_per_sm=one_task_per_sm,
            concurrent_along_axis=concurrent_along_axis, cluster_pair_params=cluster_pair_params,
            buf=buf, out_buffer=out_buffer, exchange=exchange, counter=counter, buf_slots=list(buf_slots), map_slots=list(map_slots),
            dry=dry,
            cost_inputs=list(cost_inputs))

    # ---- buffer slots (G::buf) and map slots (Maps::m) ----
    def _new_buf(self, entry: dict) -> int:
        mb = getattr(self, "max_bufs", MAX_BUFS)   # a graph may raise it (the generated layer then defines STATIC_MAX_BUFS)
        assert len(self._bufs) < mb, f"more than {mb} buffer slots (StaticMegakernel.max_bufs, config.cuh MAX_BUFS)"
        self._bufs.append(entry)
        return len(self._bufs) - 1

    def _scratch(self, name: str, nbytes, reset: int = -1) -> int:
        """A buffer only the node's tasks use (allocated by the host code; reset before each launch to the byte `reset`, -1: none),
        made by a layer method before its _add_node, which gives it the node. nbytes: an int, or a function of the node as compiled
        (0: no buffer). Returns its buffer slot."""
        size = nbytes if callable(nbytes) else (lambda n: nbytes)
        return self._new_buf({"kind": "scratch", "name": name, "fill": lambda n: (size(n), reset, False)})

    def _tensor_slot(self, tensor: DTensor) -> int:
        """The buffer slot of a graph tensor the task reads or writes by pointer (the same tensor again: the same slot)."""
        for i, b in enumerate(self._bufs):
            if b["kind"] == "tensor" and b["guid"] == tensor.guid:
                return i
        nbytes = 1
        for d in range(tensor.num_dims):
            nbytes *= tensor.dim(d)
        return self._new_buf({"kind": "tensor", "guid": tensor.guid, "fill": lambda n: (nbytes, -1, False)})

    def _map(self, kind: str, source: tuple, dims: tuple) -> int:
        """A tensor map slot (Maps::m; the same map again: the same slot). source: ("t", tensor) a graph tensor or a node's output
        by its tensor; ("b", buffer slot, byte offset); ("x", exchange buffer slot, byte offset, set) in the exchange region's set.
        kind and dims as host.cuh reads them: bf16 (rows, K, box rows), wblk (MXFP4 pieces, box pieces), wblk8 (e4m3 pieces, box
        pieces), sf (chunks, box chunks), act8 (K bytes, rows), act8kt (K bytes, rows, K tiles). Returns the slot."""
        key = (kind, (source[0], source[1].guid) + tuple(source[2:]) if source[0] == "t" else tuple(source), tuple(dims))
        for i, m in enumerate(self._maps):
            if m[3] == key:
                return i
        assert len(self._maps) < MAX_MAPS, f"more than {MAX_MAPS} tensor maps (config.cuh MAX_MAPS)"
        self._maps.append((kind, source, tuple(dims), key))
        return len(self._maps) - 1

    def _gemm_map(self, tensor: DTensor, box_rows: tuple) -> int:
        """The map slots of a bf16 [rows, K] tensor, one per box row count in box_rows (consecutive slots; the same tensor and
        boxes again: the same slots). Returns the first."""
        rows, K = tensor.dim(0), tensor.dim(1)
        for i in range(len(self._maps) - len(box_rows) + 1):
            if all(self._maps[i + j][3] == ("bf16", ("t", tensor.guid), (rows, K, b)) for j, b in enumerate(box_rows)):
                return i
        assert len(self._maps) + len(box_rows) <= MAX_MAPS, f"more than {MAX_MAPS} tensor maps (config.cuh MAX_MAPS)"
        first = len(self._maps)
        for b in box_rows:
            self._maps.append(("bf16", ("t", tensor), (rows, K, b), ("bf16", ("t", tensor.guid), (rows, K, b))))
        return first

    def exchange_layout(self):
        """The exchange region's layout, from the exchange buffers: the ones below 256 KB (smallest first, then by slot), the start
        barrier's slots, the larger ones (the same order); each 4096-aligned. Returns (one set's bytes, the start barrier's offset in
        a set, per buffer slot its offset, per buffer slot its bytes). Keep this order: the buffers' offsets change the layer's time
        (laid out in slot order instead, the same kernel is slower)."""
        from .compiler import graph_nodes
        nodes = {n.graph_idx: n for n in graph_nodes(self)}
        mb = getattr(self, "max_bufs", MAX_BUFS)
        offsets, sizes, end = [0] * mb, [0] * mb, 0
        align = lambda v: (v + 4095) // 4096 * 4096
        for i, b in enumerate(self._bufs):
            if b["kind"] == "exchange":
                sizes[i] = b["fill"](nodes[b["node"]])[0]
        order = sorted((i for i in range(len(self._bufs)) if sizes[i]), key=lambda i: (sizes[i], i))
        hello = None
        for i in order:
            if hello is None and sizes[i] >= 256 * 1024:
                hello, end = end, align(end + self.num_gpus * 16)
            offsets[i] = end
            end = align(end + sizes[i])
        if hello is None:
            hello, end = end, align(end + self.num_gpus * 16)
        return end, hello, offsets, sizes

    def l2_prefetch_weights(self, budget_mb: float = 64.0,
                            stop_at: tuple = ("kda_decode", "sparse_mla", "scaled_moe_experts",
                                              "gpt_oss_attention_split", "gpt_oss_moe_experts")) -> int:
        """STATIC_L2_PREFETCH (core.cuh kernel_begin): the layer's first GEMMs' weights (gemm_tile's weight, scaled_gemm_tile's
        weight and its scales; graph inputs) in graph order, those before the first node of a kind in stop_at (the
        attention or expert core: the GEMMs after it run long after the start, and their weights in flight at the start
        would take bandwidth from the first GEMMs) and within budget_mb (the tensor that crosses it: its first bytes up to
        it, whole MB), prefetched into L2 by the CTAs that start before the previous kernel ends (PDL): they claim 1 MB
        batches while they wait at the start barrier, so the first GEMMs read L2 (in flight during the previous kernel's
        tail, they also slow it: a smaller budget trades the one for the other). Call once the graph is built. Returns the
        bytes listed."""
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        size = {bfloat16: 2, float16: 2, float32: 4, int32: 4, int64: 8, uint8: 1}
        seen, total, self._prefetch = set(), 0, []
        for n in nodes:
            if n.name in stop_at:
                break
            ws = {"gemm_tile": n.inputs[1:2], "scaled_gemm_tile": n.inputs[1:3]}.get(n.name, [])
            for t in ws:
                if t.guid in seen or producer_of(t, nodes) is not None:
                    continue
                seen.add(t.guid)
                b = size[t.dtype]
                for d in range(t.num_dims):
                    b *= t.dim(d)
                if len(self._prefetch) == 8:   # core.cuh MAX_PF ranges
                    return total
                left = int(budget_mb * 2 ** 20) - total
                if b > left:   # the first whole MB of it that fit
                    if left >= 2 ** 20:
                        self._prefetch.append((t, left // 2 ** 20 * 2 ** 20))
                        total += left // 2 ** 20 * 2 ** 20
                    return total
                self._prefetch.append((t, b))
                total += b
        return total

    def host_slot_args(self) -> dict:
        """The host code's slot args (host.cuh): "buf.<slot>" -> "<kind> <name> <bytes> <reset> <by reader>" (the node outputs with
        their nodes' grids now), "map.<slot>" -> "<kind> <source> <dims...>"."""
        from .compiler import graph_nodes
        nodes = {n.graph_idx: n for n in graph_nodes(self)}
        names = self._tensor_names   # guid -> the graph tensor's name
        args = {}
        for slot, b in enumerate(self._bufs):
            n = nodes.get(b.get("node"))
            nbytes, reset, by_reader = b["fill"](n)
            out0 = b.get("tensor") or (n.outputs[0] if n is not None else None)
            name = {"out": lambda: names[out0.guid], "exchange": lambda: names[out0.guid],
                     "scratch": lambda: b["name"], "tensor": lambda: names[b["guid"]]}[b["kind"]]()
            args[f"buf.{slot}"] = f"{b['kind']} {name} {nbytes} {reset} {int(by_reader)}"
        set_bytes = self.exchange_layout()[0]
        for slot, (kind, source, dims, _) in enumerate(self._maps):
            if source[0] == "t":
                src = f"t:{names[source[1].guid]}"
            elif source[0] == "b":
                src = f"b:{source[1]}+{source[2]}"
            else:   # an exchange buffer: its set 0 copy is buffer slot source[1]; set k at + k sets
                src = f"b:{source[1]}+{source[2] + source[3] * set_bytes}"
            args[f"map.{slot}"] = " ".join([kind, src] + [str(d) for d in dims])
        for i, (t, b) in enumerate(self._prefetch):   # STATIC_L2_PREFETCH: "pf.<i>" -> "t:<name> <bytes>"
            args[f"pf.{i}"] = f"t:{names[t.guid]} {b}"
        return args

    def gemm_tile_layer(
        self,
        input: DTensor,     # [T, K] bf16 (K may be the weight's less a zero padding: TMA fills its missing columns with zeros)
        weight: DTensor,    # [N, K] bf16 (its columns past the input's K: zeros)
        output: DTensor,    # [T, N] fp32 ("add": int64 fixed point; "store_bf16": bf16; its buffer holds what `combine` says)
        combine: str = "slots",   # how the K parts are combined (gemm_tile.cuh Combine): "slots" (one 0xFF-prefilled slot per
                                  # K part, the reader adds them), "add" (fixed-point atomic add, a counter per 128-row block),
                                  # "store" (plain stores, one K part, a counter of tasks), "store_bf16" (the same in bf16: a
                                  # layer's final output; the compiler may use 64-row tiles)
        rows_split_over_gpus: bool = False,   # each GPU computes its part of the weight's rows (latent_down, latent_up)
        input_polled: bool = False,   # the input is a node's 0xFF-prefilled bf16 buffer, polled per 16 B straight into the ring's
                                      # stages (each task starts on its columns as soon as they are written, without a counter)
        reader_rearms: bool = True,   # "slots": the one reader of each value re-arms it (REARM); False when several tasks read
                                      # the same values (kda_decode's f_a / g_a): the kernel or the host then refills the buffer
        skip_seq: tuple = None,   # (seq_lens [T] int32, L): in a launch where every token has seq_lens <= L, each task only
                                  # counts itself (its readers read nothing then, e.g. the indexer q of dsa_index_score skip_k)
        store_parts: int = 1,   # "store": the compiler may split K into up to this many parts, part y stored at [y][T][N]
                                # (output [store_parts x T, N]: room for them all); the reader adds them (gpt_oss_gate's o,
                                # gpt_oss_attention_split's qkv)
        store_rows64: bool = False,   # "store": the plan may also split the rows in tasks of 64 (GPT-OSS's GEMMs)
        min_parts: int = 1,     # "store" with store_parts: at least this many K parts (the default grid's), e.g. where the
                                # readers wait on the whole GEMM and one part a 128-row block streams from too few SMs
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (x, y) = weight rows [R x, R x + R) times K part y. Default grid: R = 128 rows, K in 1 part (polled: the fewest K
        parts with at most RING_STAGES K tiles per task); the compiler may change grid x to R = 64 rows (the kernel template has a
        64-row tile, MMA M = 64) and grid y (K parts), in whole 128-column pieces, at least 2 per task ("store": one K part, 128 rows,
        no options; polled: 128 rows, at most RING_STAGES pieces per task, as the whole K part is written into the stages up front).
        The weight and the activation reach the task through tensor maps (map slots in Maps::m: the weight's 128- and 64-row boxes, the
        activation's; polled: the weight's 128-row box only), the output through the node's buffer slot. params = [mode, K, N,
        polled (0 / 1)[, L of skip_seq]]; map_slots = [weight map slot, activation map slot (-1: polled)]; buf_slots = [seq_lens of
        skip_seq] or none."""
        assert input.num_dims == 2 and weight.num_dims == 2 and weight.dim(1) >= input.dim(1)
        padded = weight.dim(1) > input.dim(1)   # the weight's K zero-padded (e.g. to whole K parts)
        assert not padded or (not input_polled and input.dim(1) % 8 == 0), "a padded K: not polled, 16-B input rows"
        assert output.num_dims == 2 and output.dim(1) == weight.dim(0) and weight.dim(0) % 64 == 0 and weight.dim(1) % 64 == 0
        mode, N, K, T, GPUS = COMBINE[combine], output.dim(1), weight.dim(1), self._tokens(input.dim(0)), self.num_gpus
        if combine == "store" and (store_parts > 1 or store_rows64 or padded or N % 128):
            # the layer's "store" GEMMs: K parts at [part][T][N] and the rows past N skipped (STATIC_GEMM_STORE_PARTS);
            # without it a "store" GEMM's code is the plain one
            self.gemm_store_parts = True
        assert store_parts == 1 or (combine == "store" and output.dim(0) == store_parts * T and K % (128 * store_parts) == 0), \
            "store_parts: a \"store\" GEMM whose output has room for every K part ([store_parts x T, N]), whole 128-column parts"
        assert min_parts == 1 or (store_parts >= min_parts and (K // 128) % min_parts == 0), "min_parts: whole K parts"
        self._dtypes("gemm_tile_layer", input=(input, bfloat16), weight=(weight, bfloat16),
                     output=(output, {"add": int64, "store_bf16": bfloat16}.get(combine, float32)))
        if input_polled:
            from .compiler import graph_nodes, producer_of
            p = producer_of(input, graph_nodes(self))
            if p is None or p.info["buf"] < 0 or p.info["out_buffer"](p)[1] != 0xFF:
                raise ValueError(f"gemm_tile_layer: a polled input must be a node's 0xFF-prefilled output buffer; it comes from "
                                 f"{p.name if p else 'the graph inputs'}")
            assert combine == "slots", "polled: the K parts in slots"
        assert skip_seq is None or (combine == "add" and not input_polled), "skip_seq: an \"add\" GEMM, not polled"
        if combine == "slots" and input_polled:   # this GPU's rows only: [K parts][T][N / GPUS] fp32 (gemm_tile.cuh, run_gemm_tile)
            assert rows_split_over_gpus and N % (128 * GPUS) == 0, "polled: the rows split over the GPUs, whole 128-row blocks"
            out_buffer = lambda n: (n.grid[1] * T * (N // GPUS) * 4, 0xFF, True)
        elif combine == "slots":   # [K parts][T][N] fp32, 0xFF (the reader polls the slots and re-arms them)
            out_buffer = lambda n: (n.grid[1] * T * N * 4, 0xFF, reader_rearms)
        elif combine == "add":     # [T][N] int64 fixed point, 0 before each launch
            out_buffer = lambda n: (T * N * 8, 0, False)
        elif combine == "store_bf16":   # [T][N] bf16, every value written each launch
            out_buffer = lambda n: (T * N * 2, -1, False)
        else:                      # [K parts][T][N] fp32, every value written each launch
            out_buffer = lambda n: (n.grid[1] * T * N * 4, -1, False)
        tiles = (K + 127) // 128
        if input_polled:
            parts = next(y for y in range(1, tiles + 1) if tiles % y == 0 and tiles // y <= ring_stages(T, getattr(self, "ring_stages", None)))
            params, map_slots = [mode, K, N, 1], [self._gemm_map(weight, (128,)), -1]
            changeable = {1: (128, 2, ring_stages(T, getattr(self, "ring_stages", None)))}
        else:
            parts = 1
            # (the activation's box: the MMA's N rows = config.cuh TW; T < 8: 8, the rows past the tensor read as 0)
            params, map_slots = [mode, K, N, 0], [self._gemm_map(weight, (128, 64)), self._gemm_map(input, (max(T, 8),))]
            changeable = {"store": ({0: (64, 1, 2)} if store_rows64 else {}),
                          "store_bf16": {0: (64, 1, 2)}}.get(combine, {0: (64, 1, 2), 1: (128, 2, None)})
            if store_parts > 1:   # at most store_parts parts: at least K / (128 store_parts) tiles each
                changeable[1] = (128, max(2, K // (128 * store_parts)), K // (128 * min_parts) if min_parts > 1 else None)
                parts = min_parts
            if K % 128:
                changeable.pop(1, None)
        assert combine != "add" or N % 128 == 0
        if skip_seq is not None:
            self._dtypes("gemm_tile_layer", seq_lens=(skip_seq[0], int32))
            params = params + [skip_seq[1]]
        self._add_node("gemm_tile", (N // 128 if N % 128 == 0 else N // 64, parts, 1), block_dim, [input, weight, output],
                       # a padded K: a K part reads the whole input (its slice is not a whole number of K tiles)
                       [(-1, -1 if padded else 1, -1), (0, 1, -1), (1, -1, -1)], params,
                       # K: at least 2 tiles of 128 per task (the two MMA issuers take the stages in turn, runtime.cuh issue_job;
                       # with one stage issuer 1 has no MMA and its stale accumulator would be added)
                       changeable_grid_dims=changeable, rows_split_over_gpus=rows_split_over_gpus, out_buffer=out_buffer,
                       counters={"slots": 0, "add": N // 128, "store": 1, "store_bf16": 1}[combine], map_slots=map_slots,
                       buf_slots=[] if skip_seq is None else [self._tensor_slot(skip_seq[0])])

    def scaled_gemm_tile_layer(
        self,
        input: DTensor,     # [T, K] e4m3 bytes (uint8): a group_quant node's output (then its fp32 scales [K / 128][T])
        weight: DTensor,    # [N, K] e4m3 bytes (uint8), in 128 x 128 pieces [N / 128][K / 128] (fp8_fp32scale_weights)
        weight_scales: DTensor,   # the checkpoint's fp32 block scales: [N / 128, K / 128], or [N / 256, K / 128, 2] (gate_up)
        output: DTensor,    # [T, N] fp32 ("add": int64 fixed point; "store_bf16": bf16; its buffer holds what `combine` says)
        combine: str = "add",   # as gemm_tile_layer: "slots", "add", "store" or "store_bf16" (a layer's final output)
        skip_seq: tuple = None,   # as gemm_tile_layer's: (seq_lens [T] int32, L), an "add" GEMM whose readers read nothing in a
                                  # launch where every token has seq_lens <= L (e.g. GLM-5.3's indexer q, dsa_index_score skip_k)
        ue8m0: bool = False,      # the weight scales [N / 128, K / 128] and the input's are powers of two (the weight
                                  # requantized as SGLang does for DeepGEMM on Blackwell; the input from a ue8m0 node): the
                                  # MMA applies them, one accumulator per issuer (scale layout 2)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare an FP8 GEMM with fp32 scales (tasks/scaled_gemm_tile.cuh).

        Task (x, y) computes 128 weight rows and K part y.
        Each piece has its own accumulator. The epilogue applies weight and activation scales before it adds the partial sums.
        Grid y divides K into parts of whole 128-column tiles. The "store" and "store_bf16" modes require one K part.
        The scale values come from the checkpoint. Their layout selects the scale for each weight row:
          BlockScales: [N / 128, K / 128], one scale per piece (pack_w2).
          GateUpScales: [N / 256, K / 128, 2], separate gate and up scales (pack_w13).
        A GateUpScales piece holds 64 gate rows, then 64 up rows.
        Tensor maps load weights and activations. Pointers load fp32 weight scales.
        Weight maps cover one or two pieces. Activation maps cover one or two K tiles, in both exchange sets.
        params = [mode, K, N, scale layout (0 BlockScales, 1 GateUpScales, 2 UE8M0 BlockScales)[, L of skip_seq]].
        buf_slots = [weight scale buffer slot[, seq_lens of skip_seq]]. map_slots = [weight map slot, activation map slot].
        """
        from .compiler import graph_nodes, producer_of
        assert input.num_dims == 2 and weight.num_dims == 2 and weight.dim(1) == input.dim(1)
        mode, N, K, T = COMBINE[combine], weight.dim(0), weight.dim(1), self._tokens(input.dim(0))
        self._dtypes("scaled_gemm_tile_layer", input=(input, uint8), weight=(weight, uint8), weight_scales=(weight_scales, float32),
                     output=(output, {"add": int64, "store_bf16": bfloat16}.get(combine, float32)))
        assert output.num_dims == 2 and output.dim(0) == input.dim(0) and output.dim(1) == N and N % 128 == 0 and K % 128 == 0
        q = producer_of(input, graph_nodes(self))
        # The task reads the zq32 layout in the exchange region and waits for the counter of the producer. The producer is
        # a group_quant node, or a node with the same output (dsa_q_norm_quant).
        if q is None or not q.info["exchange"] or q.info["counter"] < 0 or q.info["out_buffer"](q)[0] != zq32_bytes(T, K):
            raise ValueError("scaled_gemm_tile_layer: the input must be the z_q output of a group_quant node (or of a node "
                             "with the same output: the zq32 layout in the exchange region, a counter of its tasks)")
        if any(n.name == "allreduce_send" and n.info["buf_slots"][0] == q.info["buf"] for n in graph_nodes(self)):
            raise ValueError("scaled_gemm_tile_layer: an allreduce_send node already re-arms this input after moe_experts; add the "
                             "scaled_gemm_tile node before it (allreduce_send_layer re-arms z_q only when moe_experts is its only reader)")
        dims = tuple(weight_scales.dim(i) for i in range(weight_scales.num_dims))
        layouts = {(N // 128, K // 128): 0, (N // 256, K // 128, 2): 1}
        if dims not in layouts:
            raise ValueError(f"scaled_gemm_tile_layer: weight scales {dims}, expected one of {list(layouts)}")
        layout = layouts[dims]
        if ue8m0:
            flag = {"group_quant": 1, "dsa_q_norm_quant": 3}.get(q.name)   # the producer's ue8m0 param
            if layout != 0 or flag is None or len(q.params) <= flag or not q.params[flag]:
                raise ValueError("scaled_gemm_tile_layer: ue8m0 needs BlockScales [N / 128, K / 128] and an input from a "
                                 "ue8m0 group_quant or dsa_q_norm_quant node")
            layout = 2
        assert skip_seq is None or combine == "add", "skip_seq: an \"add\" GEMM"
        params, bufs = [mode, K, N, layout], [self._tensor_slot(weight_scales)]
        if skip_seq is not None:
            self._dtypes("scaled_gemm_tile_layer", seq_lens=(skip_seq[0], int32))
            params, bufs = params + [skip_seq[1]], bufs + [self._tensor_slot(skip_seq[0])]
        out_buffer = {"slots": lambda n: (n.grid[1] * T * N * 4, 0xFF, True),   # as gemm_tile_layer (not polled)
                      "add": lambda n: (T * N * 8, 0, False),
                      "store": lambda n: (T * N * 4, -1, False),
                      "store_bf16": lambda n: (T * N * 2, -1, False)}[combine]
        pieces = N // 128 * (K // 128)
        wmap = self._map("wblk8", ("t", weight), (pieces, 1))
        assert self._map("wblk8", ("t", weight), (pieces, 2)) == wmap + 1
        amap = None
        for kind, dims in (("act8", (K, T)), ("act8kt", (K, T, 2))):   # set 0, then set 1; the same maps as moe_experts' z_q
            for s in (0, 1):
                m = self._map(kind, ("x", q.info["buf"], 0, s), dims)
                amap = m if amap is None else amap
                assert m == amap + (2 if kind == "act8kt" else 0) + s, "scaled_gemm_tile: the four activation maps in consecutive slots"
        self._add_node("scaled_gemm_tile", (N // 128, 1, 1), block_dim, [input, weight, weight_scales, output],
                       # the input whole: each task waits until all group_quant tasks are counted
                       [(-1, -1, -1), (0, 1, -1), (-1, -1, -1), (1, -1, -1)], params,
                       changeable_grid_dims={1: (128, 1, None)} if combine in ("slots", "add") else {},
                       out_buffer=out_buffer, counters={"slots": 0, "add": N // 128, "store": 1, "store_bf16": 1}[combine],
                       buf_slots=bufs, map_slots=[wmap, amap])

    def topk_route_layer(
        self,
        input: DTensor,     # router logits [T, N] fp32: the E experts' rows, then padding (N >= E, e.g. a router padded to whole
                            # 128-row tiles)
        bias: DTensor,      # score correction bias [E] fp32
        output: DTensor,    # routing pairs [T, K x sub_experts + shared_experts] int64
        routed_scaling_factor: float = None,   # multiplies the routed weights (None: no scaling)
        sub_experts: int = 1,   # each expert is this many experts of the expert bank (its intermediate in parts): expert e gives
                                # the pairs (e sub_experts + j, weight), j < sub_experts
        shared_experts: int = 0,   # bank experts every token also gets, after its routed pairs: (E sub_experts + s, 1.0), s <
                                   # shared_experts (a shared expert run in the experts node's queue, e.g. GLM-5.3-Flash's as 2)
        valid_rows: int = None,    # the live rows (default all T): a serving framework's speculative verify step of fewer rows
                                   # than T; a row past them is not routed (its routed pairs: the shared experts, or expert 0,
                                   # at weight 0: no expert of its own is streamed)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task t = token t: adds the router's partial sums of row t, top K ((output.dim(1) - shared_experts) / sub_experts)
        of the E experts (bias.dim(0)). params = [E, K], [E, K, the routed scaling factor as fp32 bits], with sub-experts [E, K,
        the scaling factor's bits (0: none), sub_experts], with shared experts [E, K, bits, sub_experts, shared_experts],
        with valid_rows < T [E, K, bits, sub_experts, shared_experts, valid_rows]."""
        T, E, DUP, SH = self._tokens(input.dim(0)), bias.dim(0), sub_experts, shared_experts
        self._dtypes("topk_route_layer", input=(input, float32), bias=(bias, float32), output=(output, int64))
        assert input.num_dims == 2 and input.dim(1) >= E and input.dim(1) % 4 == 0 and bias.num_dims == 1
        assert output.num_dims == 2 and output.dim(0) == T and DUP >= 1 and SH >= 0 and (output.dim(1) - SH) % DUP == 0
        K = (output.dim(1) - SH) // DUP
        if routed_scaling_factor is not None and not (math.isfinite(routed_scaling_factor) and routed_scaling_factor > 0):
            # the kernel reads the fp32 bits 0 as "no scaling": 0.0 would not scale
            raise ValueError(f"topk_route_layer: routed_scaling_factor must be finite and > 0 (or None), not {routed_scaling_factor}")
        params = [E, K] if routed_scaling_factor is None else [E, K, float_bits(routed_scaling_factor)]
        if DUP > 1 or SH > 0:
            params = params + [0] * (3 - len(params)) + [DUP]
        if SH > 0:
            params.append(SH)
        if valid_rows is not None and valid_rows != T:
            if not 0 < valid_rows < T:
                raise ValueError(f"topk_route_layer: valid_rows {valid_rows} must be in 1 .. {T}")
            params = params + [0] * (5 - len(params)) + [valid_rows]
        self._add_node("topk_route", (output.dim(0), 1, 1), block_dim, [input, bias, output],
                       [(0, -1, -1), (-1, -1, -1), (0, -1, -1)], params,
                       out_buffer=lambda n: (T * (K * DUP + SH) * 8, 0xFF, False),   # the pairs, u64, polled by every moe_experts task
                       buf_slots=[self._tensor_slot(bias)], dry=True, cost_inputs=[0])   # adds the router's K parts

    def topk_route_live_rows(self, live: DTensor):
        """Route only the rows t with live[t] > 0. live is a run-time table [T] int32, a graph input (for example the
        seq_lens of a serving batch). For a row with live[t] <= 0, every topk_route node of the graph writes the pairs
        of an idle row, as for a row t >= valid_rows (no expert of its own). Attach live after the graph's nodes: the
        node indices, and so the plans, stay the same. buf_slots of each node: + [live]."""
        from .compiler import graph_nodes, producer_of
        self._dtypes("topk_route_live_rows", live=(live, int32))
        assert live.num_dims == 1 and live.dim(0) == self.tokens
        nodes = [n for n in graph_nodes(self) if n.name == "topk_route"]
        if not nodes or producer_of(live, graph_nodes(self)) is not None:
            raise ValueError("topk_route_live_rows: a graph with topk_route nodes, and live a graph input")
        for n in nodes:
            assert len(n.info["buf_slots"]) == 1, "topk_route_live_rows: once per node"
            n.info["buf_slots"].append(self._tensor_slot(live))

    def sum_quant_send_layer(
        self,
        input: DTensor,     # latent z [T, L] fp32
        output: DTensor,    # z_q [T, L] e4m3 bytes (uint8)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task x = columns [128 x, 128 x + 128) of z: adds latent_down's partial sums, MXFP8, sends to every GPU. Divided among
        the GPUs like latent_down's rows. Its output (z_q, then its scale chunks) is in the exchange region: every GPU writes its
        columns into every GPU's copy; 0xFF before the first launch, re-armed by the node after moe_experts (allreduce_send).
        params = [L] (z's width)."""
        T, L = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("sum_quant_send_layer", input=(input, float32), output=(output, uint8))
        assert input.num_dims == 2 and output.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, L) and L % 128 == 0
        self._add_node("sum_quant_send", (output.dim(1) // 128, 1, 1), block_dim, [input, output],
                       [(1, -1, -1), (1, -1, -1)], [L], rows_split_over_gpus=True,
                       out_buffer=lambda n: (zq_bytes(T, L), 0xFF, True), exchange=True, cost_inputs=[0])   # adds latent_down's K parts

    def group_quant_layer(
        self,
        input: DTensor,     # x [T, L] bf16: a graph input (each GPU has all of x), or a node's output (h_s of silu_and_mul)
        output: DTensor,    # z_q [T, L] e4m3 bytes (uint8)
        token_tiles: int = 1,   # each 128-column group in this many tasks of T / token_tiles tokens (grid y; a multiple of
                                # 8 tokens each): at T = 64 a task of all tokens quantizes 8 tokens a warp, on L / 128 SMs
        ue8m0: bool = False,    # each scale rounded up to a power of two (SGLang's scale_ue8m0 for DeepGEMM on Blackwell),
                                # for a UE8M0 scaled_gemm_tile; the scales keep their fp32 layout
        block_dim: tuple = (256, 1, 1),
    ):
        """Quantize one 128-column group per task, with a separate scale for each token.

        Use s = max(amax, 1e-10) / 448 (ue8m0: the power of two at or above it) and q = e4m3(x / s).
        Store z_q in this GPU's exchange region, followed by fp32 scales [L / 128][T].
        Before each launch, fill the output with 0xFF for scaled_moe_experts to poll.
        Each task increments the completion counter after all its stores.
        scaled_gemm_tile waits for all these tasks before its TMA loads.
        params = [L[, 1: ue8m0]]. buf_slots = [x's buffer slot], or [-1] if a node produces x.
        """
        from .compiler import graph_nodes, producer_of
        T, L = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("group_quant_layer", input=(input, bfloat16), output=(output, uint8))
        assert input.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, L) and L % 128 == 0
        p = producer_of(input, graph_nodes(self))
        if p is not None and (p.info["buf"] < 0 or p.info["counter"] < 0 or p.info["exchange"]):
            raise ValueError(f"group_quant_layer: x from {p.name}: it must be a node's output buffer on this GPU (not in the "
                             f"exchange region) whose node counts its tasks")
        assert token_tiles == 1 or (T % token_tiles == 0 and T // token_tiles % 8 == 0)
        self._add_node("group_quant", (L // 128, token_tiles, 1), block_dim, [input, output],
                       # x from a node: each task waits until all its tasks are counted
                       [(1, -1, -1) if p is None else (-1, -1, -1), (1, -1, -1)], [L] + ([1] if ue8m0 else []),
                       out_buffer=lambda n: (zq32_bytes(T, L), 0xFF, False), exchange=True,
                       counters=1, buf_slots=[-1 if p is not None else self._tensor_slot(input)])

    def situ_and_mul_layer(
        self,
        input: DTensor,     # shared gate_up [T, 2 * SHR] int64 fixed point (a gemm_tile node's output, combine "add")
        output: DTensor,    # h_s [T, SHR] bf16
        block_dim: tuple = (256, 1, 1),
    ):
        """Task x = h_s features [F x, F x + F), from the gate and up columns of those features in shared gate_up (blocks of 128
        columns: 64 gate, then their 64 up). Default F = 64 (12 tasks); the compiler may give F = 32, 64, 96 or 128 (24, 12, 8, 6
        tasks): grid x in units of 32 columns, at most 8 per task of the input (F = 128 reads 256 input columns)."""
        T, SHR = self._tokens(input.dim(0)), output.dim(1)
        self._dtypes("situ_and_mul_layer", input=(input, int64), output=(output, bfloat16))
        assert input.num_dims == 2 and output.num_dims == 2 and input.dim(1) == 2 * SHR and output.dim(0) == T and SHR % 64 == 0
        self._add_node("situ_and_mul", (output.dim(1) // 64, 1, 1), block_dim, [input, output],
                       [(1, -1, -1), (1, -1, -1)], [], changeable_grid_dims={0: (32, 1, 8)},
                       out_buffer=lambda n: (T * SHR * 2, -1, False), counters=1,   # h_s bf16; a count of tasks
                       cost_inputs=[0])   # waits for shared gate_up's K parts

    def silu_and_mul_layer(
        self,
        input: DTensor,     # shared gate_up [T, 2 * SHR] int64 fixed point (a gemm_tile or scaled_gemm_tile node, combine "add")
        output: DTensor,    # h_s [T, SHR] bf16
        swiglu_limit: float = None,   # gate clamped to at most this, up to [-limit, limit] first (GLM-5.3-Flash: 10); None: none
        block_dim: tuple = (256, 1, 1),
    ):
        """Compute h_s = bf16(SiLU(gate) * up) for the shared expert. params = [] or [the swiglu limit as fp32 bits].

        Task x writes features [F x, F x + F). Each input block holds 64 gate values, then 64 up values.
        The default F is 64. The compiler can select F = 32, 64, 96, or 128 when SHR is divisible by F.
        The grid uses units of 32 input columns, with at most 8 units per task.
        F = 128 reads 256 input columns. tasks/silu_and_mul.cuh implements this task.
        situ_and_mul_layer implements K3's different activation, SiTU.
        """
        T, SHR = self._tokens(input.dim(0)), output.dim(1)
        self._dtypes("silu_and_mul_layer", input=(input, int64), output=(output, bfloat16))
        assert input.num_dims == 2 and output.num_dims == 2 and input.dim(1) == 2 * SHR and output.dim(0) == T and SHR % 64 == 0
        assert swiglu_limit is None or (math.isfinite(swiglu_limit) and swiglu_limit > 0)
        self._add_node("silu_and_mul", (output.dim(1) // 64, 1, 1), block_dim, [input, output],
                       [(1, -1, -1), (1, -1, -1)], [] if swiglu_limit is None else [float_bits(swiglu_limit)],
                       changeable_grid_dims={0: (32, 1, 8)},
                       out_buffer=lambda n: (T * SHR * 2, -1, False), counters=1,   # h_s bf16; a count of tasks
                       cost_inputs=[0])   # waits for shared gate_up's K parts

    def moe_experts_layer(
        self,
        z_q: DTensor, pairs: DTensor,        # z_q uint8 (sum_quant_send's output), the routing pairs int64 (topk_route's)
        w13: DTensor, w13_scales: DTensor,   # MXFP4 weights and their scales, uint8 (the scales read through the tensor maps only)
        w2: DTensor, w2_scales: DTensor,
        output: DTensor,    # R [T x K, L] fp32: this GPU's routed rows, one per (token, routed expert k); allreduce_send adds a
                            # token's K in order (shared down is its own gemm_tile node)
        block_dim: tuple = (256, 1, 1),
    ):
        """One task per SM (task x on SM x); the SMs take the expert work from a queue at run time; the output rows are the
        node's buffer. Declares what its kernel template (tasks/moe_experts.cuh ExpertSlots) reads: h_q and its scales (scratch),
        the tensor maps of the expert weights and scales, of z_q (both sets of the exchange region) and of h_q; its counters: the
        SMs done, the queue's next entry, per expert slot (T x K of them) the W13 items done (one line, one line, T x K / 32 lines).
        Sizes: E experts and K per token (pairs, topk_route's params), L = z_q's width, IR = the expert intermediate on this GPU
        (w13 [E, 2 IR, L / 2] MXFP4 bytes, w2 [E, L, IR / 2]; their scales one byte per 32 values); params = [IR]."""
        T, K, L = self._tokens(pairs.dim(0)), pairs.dim(1), z_q.dim(1)
        E, IR = w13.dim(0), w13.dim(1) // 2
        NSLOT, KT_L, KT2 = T * K, L // 128, IR // 128
        self._dtypes("moe_experts_layer", z_q=(z_q, uint8), pairs=(pairs, int64), w13=(w13, uint8), w13_scales=(w13_scales, uint8),
                     w2=(w2, uint8), w2_scales=(w2_scales, uint8), output=(output, float32))
        assert w13.num_dims == 3 and (w13.dim(1), w13.dim(2)) == (2 * IR, L // 2) and IR % 128 == 0 and L % 128 == 0
        assert w2.num_dims == 3 and (w2.dim(0), w2.dim(1), w2.dim(2)) == (E, L, IR // 2)
        assert (w13_scales.dim(0), w13_scales.dim(1), w13_scales.dim(2)) == (E, 2 * IR, L // 32)
        assert (w2_scales.dim(0), w2_scales.dim(1), w2_scales.dim(2)) == (E, L, IR // 32)
        assert (output.dim(0), output.dim(1)) == (T * K, L)
        from .compiler import graph_nodes, producer_of
        zq = producer_of(z_q, graph_nodes(self))
        if zq is None or not zq.info["exchange"]:
            raise ValueError("moe_experts_layer: z_q must be a node's output in the exchange region (sum_quant_send_layer)")
        route = producer_of(pairs, graph_nodes(self))
        if route is None or route.name != "topk_route" or list(route.params) != [E, K]:
            raise ValueError(f"moe_experts_layer: the pairs must be a topk_route node's over the {E} experts of w13")
        nbytes = lambda t: t.dim(0) * t.dim(1) * t.dim(2)
        hq = self._scratch("moe_experts.h_q", NSLOT * T * IR)                        # every row written before its counter lets W2 read it
        hsf = self._scratch("moe_experts.h_q_scales", NSLOT * KT2 * SF_CHUNK, 0)     # the scale chunks' unused bytes stay 0
        w13_pieces, w2_pieces = nbytes(w13) // 8192, nbytes(w2) // 8192              # MXFP4: 128 x 128 pieces of 8 KB, scales 512 B each
        maps = []
        for weight, scales, pieces in ((w13, w13_scales, w13_pieces), (w2, w2_scales, w2_pieces)):
            maps += [self._map("wblk", ("t", weight), (pieces, 1)), self._map("wblk", ("t", weight), (pieces, 2)),
                      self._map("sf", ("t", scales), (pieces, 1)), self._map("sf", ("t", scales), (pieces, 2))]
        for kind, offset, dims in (("act8", 0, (L, T)), ("act8kt", 0, (L, T, 2)), ("sf", T * L, (KT_L, KT_L))):
            first = self._map(kind, ("x", zq.info["buf"], offset, 0), dims)      # z_q in set 0, then set 1 (the next slot)
            assert self._map(kind, ("x", zq.info["buf"], offset, 1), dims) == first + 1
            maps.append(first)
        maps += [self._map("act8kt", ("b", hq, 0), (IR, NSLOT * T, KT2)), self._map("sf", ("b", hsf, 0), (NSLOT * KT2, KT2))]
        tensors = [z_q, pairs, w13, w2, output]
        self._add_node("moe_experts", (self._num_sms(), 1, 1), block_dim, tensors, [(-1, -1, -1)] * len(tensors),
                       [IR], one_task_per_sm=True, out_buffer=lambda n: (T * K * L * 4, -1, False), counters=32 * 2 + NSLOT,
                       buf_slots=[hq, hsf], map_slots=maps)

    def scaled_moe_experts_layer(
        self,
        z_q: DTensor, pairs: DTensor,        # z_q uint8 (group_quant's output), the routing pairs int64 (topk_route's)
        w13: DTensor, w13_scales: DTensor,   # e4m3 weights (uint8) and their fp32 block scales (read by pointer)
        w2: DTensor, w2_scales: DTensor,
        output: DTensor,    # R [T x K, L] fp32: this GPU's routed rows, one per (token, routed expert k); allreduce_send adds a
                            # token's K in order
        swiglu_limit: float = None,   # gate clamped to at most this, up to [-limit, limit] first (GLM-5.3-Flash: 10); None: none
        prof: DTensor = None,   # int64 [SMs, 256], a graph input: per-SM stamps of the node's phases (scaled_moe::moe_prof_event:
                                # W13 items, W2 tiles, the ring switch, the W2 loaders' waits); None: none compiled in
        many_token_epilogue: bool = True,   # T >= 32: a two-item W13 entry keeps both items' h in shared memory (the slots of
                                            # many tokens: their T-wide SiLU in a loop); False: the per-item epilogue of T < 32
        w2_in_slot_order: bool = False,     # the W2 tiles in the slots' index order instead of the queue's slot order (the
                                            # shared experts first, order_slots at T >= 32)
        last: DTensor = None,   # T = 64: int32 [1 + 40], a graph tensor the launches share (zeros at first): the node writes the
                                # experts its queue took first, and the next launch brings their W13 weights into L2 while its
                                # routing lands (scaled_moe::Slots PFE, LAST); None: the bank's first 40 experts
        w2_ue8m0: bool = False,   # T = 64 with every row live and the many-token epilogue: w2 / w2_scales are requantized to
                                  # power-of-two scales (fp8_fp32scale_weights.pack_w2(ue8m0=True), SGLang's DeepGEMM
                                  # requantization), h_q's scales are rounded up to powers of two and the W2 MMA applies both
                                  # (scaled_moe::Slots W2UE)
        w13_ue8m0: bool = False,  # T = 64 with every row live and the many-token epilogue: w13 / w13_scales are requantized
                                  # to power-of-two scales (fp8_fp32scale_weights.pack_w13(ue8m0=True)) and z_q comes from a
                                  # group_quant_layer(ue8m0=True); the W13 MMA applies both scales, one accumulator an item
                                  # (scaled_moe::Slots W13UE)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the routed FP8 experts in tasks/scaled_moe_experts.cuh.

        Weights retain the checkpoint's e4m3 bytes and fp32 scales for 128 x 128 blocks.
        Activations x and h use e4m3, with an fp32 scale per token and 128 values. The expert activation is SiLU.
        One task runs on each SM. The SMs take expert work from a shared queue and write routed output rows.
        buf_slots: the scratch buffers for h_q and its scales, the fp32 weight scales (by pointer), then the profile
        buffer (or -1) and the scratch of the split mode.
        map_slots: the tensor maps of the weights, of z_q in both exchange sets, and of h_q (scaled_moe::Slots).
        Counters track completed SMs, the next queue entry and completed W13 items per expert slot. The first two counters
        each reserve 32 words. The third reserves NSLOT words, then the pair counters of the two-SM W13 groups: of the
        single-item W13 entries (num_sms / 2 words; a layer of few live rows: topk_route's valid_rows, e.g. 1 or 2 of T = 8),
        else of the split mode (MOE_SPLIT_SLOTS x IR / 128 words).
        E is the expert count. K is the experts per token. L is the hidden width.
        IR is this GPU's expert intermediate width: 128 or 256. GLM-5.3 therefore needs TP8 or TP16. A wider intermediate (GLM-5.3-
        Flash at TP4: 512) is sub-experts: topk_route_layer(sub_experts=) and a bank of E x sub_experts experts; then E and K here
        are the bank's (topk_route's times sub_experts). A shared expert can be in the bank too (topk_route_layer(shared_experts=),
        its sub-experts after the routed ones, every token's, weight 1): its rows are then the last of each token's in R.
        Weight layouts from fp8_fp32scale_weights:
          w13: [E, 2 IR, L] e4m3 bytes; scales: [E, IR / 128, L / 128, 2] fp32 (gate, up).
          w2: [E, L, IR] e4m3 bytes; scales: [E, L / 128, IR / 128] fp32.
        z_q must come from group_quant_layer. params = [IR], [IR, the swiglu limit as fp32 bits] or [IR, the limit's bits or 0,
        the options (scaled_moe::Slots OPTS_: 1 no many-token epilogue, 2 the W2 tiles in slot order, 4 w2_ue8m0,
        8 w13_ue8m0)].
        """
        from .compiler import graph_nodes, producer_of
        T, K, L = self._tokens(pairs.dim(0)), pairs.dim(1), z_q.dim(1)
        E, IR = w13.dim(0), w13.dim(1) // 2
        # expert slots (scaled_moe::Slots NSLOT): at most every pair its own expert, at most every expert of the bank (T = 64)
        NSLOT, KT_L, KT2 = min(T * K, (E + 31) // 32 * 32), L // 128, IR // 128
        self._dtypes("scaled_moe_experts_layer", z_q=(z_q, uint8), pairs=(pairs, int64), w13=(w13, uint8),
                     w13_scales=(w13_scales, float32), w2=(w2, uint8), w2_scales=(w2_scales, float32), output=(output, float32))
        dims = lambda t: tuple(t.dim(i) for i in range(t.num_dims))
        assert dims(w13) == (E, 2 * IR, L) and dims(w2) == (E, L, IR) and IR % 128 == 0 and L % 128 == 0 and KT2 <= 2
        assert dims(w13_scales) == (E, IR // 128, KT_L, 2) and dims(w2_scales) == (E, KT_L, KT2)
        assert (output.dim(0), output.dim(1)) == (T * K, L)
        if any(n.name in ("moe_experts", "scaled_moe_experts") for n in graph_nodes(self)):
            # the expert phase switch runs once per kernel (KernelLocals::ring_relaid): a second expert node would skip it
            raise ValueError("scaled_moe_experts_layer: the graph already has an expert node; one expert node per graph")
        zq = producer_of(z_q, graph_nodes(self))
        if zq is None or zq.name != "group_quant":
            raise ValueError("scaled_moe_experts_layer: z_q must be a group_quant node's output")
        route = producer_of(pairs, graph_nodes(self))
        dup = route.params[3] if route is not None and len(route.params) >= 4 and route.params[3] > 1 else 1
        shared = route.params[4] if route is not None and len(route.params) >= 5 else 0   # (params[5]: its live rows)
        if route is None or route.name != "topk_route" or [p * dup + shared for p in route.params[:2]] != [E, K]:
            raise ValueError(f"scaled_moe_experts_layer: the pairs must be a topk_route node's over the {E} experts of w13")
        assert swiglu_limit is None or (math.isfinite(swiglu_limit) and swiglu_limit > 0)
        hq = self._scratch("scaled_moe_experts.h_q", NSLOT * T * IR)          # every row written before its counter lets W2 read it
        # the single-item W13 entries (scaled_moe::Slots SINGLE: the live rows' slots have at most num_sms W13 items, and h_q's
        # scales can hold their amax too: T >= 8 as the buffer is; a layer of fewer tokens has it sized for both)
        live = route.params[5] if len(route.params) >= 6 and route.params[5] > 0 else T
        nsm = self._num_sms()
        single = (live * (K - shared) + shared) * (IR // 64) <= nsm and (T < 8 or 2 * NSLOT * KT2 >= 3 * nsm)
        hsf_floats = NSLOT * T * KT2
        if T < 8:   # whole 16-B words: W2 copies a slot's scales as such (T = 1: 8 bytes a slot)
            hsf_floats = -(-max(hsf_floats, nsm * T // 2 + nsm * T if single else 0) // 4) * 4
        hsf = self._scratch("scaled_moe_experts.h_q_scales", hsf_floats * 4)   # written before its counter lets W2 read it
        w13_pieces, w2_pieces = E * 2 * IR * L // 16384, E * L * IR // 16384   # one 128 x 128 e4m3 piece: 16 KB
        bufs = [hq, hsf, self._tensor_slot(w13_scales), self._tensor_slot(w2_scales)]
        if prof is not None:   # buffer slot 4 (scaled_moe::Slots PROF)
            self._dtypes("scaled_moe_experts_layer", prof=(prof, int64))
            assert (prof.dim(0), prof.dim(1)) == (self._num_sms(), MOE_PROF_WORDS), "prof: [SMs, MOE_PROF_WORDS] int64"
            bufs.append(self._tensor_slot(prof))
        # buffer slot 5 (scaled_moe::Slots SPLIT): the split W13 mode (h_quant_split_tok): h fp32 [MOE_SPLIT_SLOTS][T][IR],
        # then the per-token amax [MOE_SPLIT_SLOTS][IR / 64][T]. Every value is written before its group's counter lets
        # another SM read it. Only where the mode can run (scaled_moe::Slots CAN_SPLIT: not single, T <= 32), else -1
        can_split = not single and T <= 32
        split = self._scratch("scaled_moe_experts.split",
                              MOE_SPLIT_SLOTS * T * IR * 4 + MOE_SPLIT_SLOTS * (IR // 64) * T * 4) if can_split else -1
        bufs += ([] if prof is not None else [-1]) + [split]
        if last is not None:   # buffer slot 6 (scaled_moe::Slots LAST)
            self._dtypes("scaled_moe_experts_layer", last=(last, int32))
            assert T == 64 and last.dim(0) == 1 + 40, "last: int32 [1 + scaled_moe::Slots PFE], a T = 64 layer"
            bufs.append(self._tensor_slot(last))
        maps = [self._map("wblk8", ("t", w13), (w13_pieces, 1)), self._map("wblk8", ("t", w13), (w13_pieces, 2)),
                self._map("wblk8", ("t", w2), (w2_pieces, 1)), self._map("wblk8", ("t", w2), (w2_pieces, 2))]
        for kind, dims_ in (("act8", (L, T)), ("act8kt", (L, T, 2))):
            first = self._map(kind, ("x", zq.info["buf"], 0, 0), dims_)       # z_q in set 0, then set 1 (the next slot)
            assert self._map(kind, ("x", zq.info["buf"], 0, 1), dims_) == first + 1
            maps.append(first)
        maps.append(self._map("act8kt", ("b", hq, 0), (IR, NSLOT * T, min(KT2, 2))))   # a W2 unit's K tiles (at most 2)
        w2c = T == 64 and live == T and many_token_epilogue and not single   # scaled_moe::Slots W2C's layer
        if w2_ue8m0 and not (w2c and KT2 == 2):
            raise ValueError("scaled_moe_experts_layer: w2_ue8m0 needs T = 64, every row live, the many-token epilogue and "
                             "IR = 256 (scaled_moe::Slots W2UE)")
        if w13_ue8m0 and not (w2c and KT_L % 2 == 0 and KT_L <= 64):
            raise ValueError("scaled_moe_experts_layer: w13_ue8m0 needs T = 64, every row live, the many-token epilogue and "
                             "L / 128 even, at most 64 (scaled_moe::Slots W13UE)")
        if w13_ue8m0 and not (len(zq.params) >= 2 and zq.params[1] != 0):
            raise ValueError("scaled_moe_experts_layer: w13_ue8m0 needs z_q from group_quant_layer(ue8m0=True) (power-of-two "
                             "scales for the W13 MMA)")
        tensors = [z_q, pairs, w13, w2, output]
        # T = 64's shared-memory layout has only the many-token W13 epilogue (the other: an illegal access)
        assert many_token_epilogue or T <= 32, "scaled_moe_experts_layer: many_token_epilogue=False needs T <= 32"
        opts = ((0 if many_token_epilogue else 1) | (2 if w2_in_slot_order else 0) | (4 if w2_ue8m0 else 0) |
                (8 if w13_ue8m0 else 0))
        params = [IR] if swiglu_limit is None else [IR, float_bits(swiglu_limit)]
        if opts:
            params = [IR, params[1] if len(params) > 1 else 0, opts]
        # the pair counters of the single-item W13 entries, else of the split mode's groups
        pairc = nsm // 2 if single else MOE_SPLIT_SLOTS * KT2 if can_split else 0
        self._add_node("scaled_moe_experts", (self._num_sms(), 1, 1), block_dim, tensors, [(-1, -1, -1)] * len(tensors),
                       params, one_task_per_sm=True,
                       out_buffer=lambda n: (T * K * L * 4, -1, False),
                       counters=32 * 2 + NSLOT + pairc, buf_slots=bufs, map_slots=maps)

    def allreduce_send_layer(
        self,
        input: DTensor,         # fp32 [T x G, W], a node's output buffer: G rows per token (added in order), e.g. this GPU's routed
                                # rows R [T x 16, LAT] (moe_experts, scaled_moe_experts) or S [T, H] (the shared down node)
        output: DTensor,        # what is sent: [T, W] bf16 (its buffer: [num_gpus][T][W] bf16 in the exchange region)
        num_tasks: int = None,  # slices of the partial sum; default: one per task of the producer (as its grid is now)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task x: slice x of this GPU's partial sum (bf16) to every GPU, into this GPU's slot of the node's output (in the exchange
        region), once the input's producer is done (all its tasks, counted in its counter). params = [W, G, FX]. When the producer is
        moe_experts or scaled_moe_experts, re-arm z_q here only if that producer is its sole reader.
        buf_slots = [z_q's buffer slot] enables re-arm; [-1] disables it. With other readers, reset z_q before each launch instead.
        Declare all other z_q readers before this call so the reader check sees them."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        # a gemm_tile node's K parts in slots (no counter: each part is polled, tasks/allreduce_send.cuh)
        # (polled: rows of this GPU only, the same layout with one GPU)
        slots_src = (p is not None and p.name == "gemm_tile" and p.params[0] == COMBINE["slots"] and
                     (p.params[3] == 0 or self.num_gpus == 1))
        if p is None or p.info["buf"] < 0 or (p.info["counter"] < 0 and not slots_src):
            raise ValueError(f"allreduce_send_layer: the input must be a node's output buffer whose node counts its tasks, or a "
                             f"gemm_tile node's output in slots; it comes from {p.name if p else 'the graph inputs'}")
        T, W, GPUS = self._tokens(output.dim(0)), output.dim(1), self.num_gpus
        fx = input.dtype == int64   # a COMBINE_ADD GEMM's sums (its K parts): a task per 128-column block, after its parts
        if fx:
            if p.name not in ("gemm_tile", "scaled_gemm_tile") or p.params[0] != 1:
                raise ValueError("allreduce_send_layer: an int64 input is a COMBINE_ADD GEMM's output")
            assert W % 128 == 0 and input.dim(0) == T
            self._dtypes("allreduce_send_layer", output=(output, bfloat16))
            num_tasks = W // 128
        else:
            self._dtypes("allreduce_send_layer", input=(input, float32), output=(output, bfloat16))
        assert input.dim(0) % T == 0 and input.dim(1) == W and W % 8 == 0
        assert not slots_src or input.dim(0) == T, "allreduce_send_layer: a gemm_tile input has one row per token"
        rearm = -1
        if p.name in ("moe_experts", "scaled_moe_experts"):   # z_q: its first input; another reader (scaled_gemm_tile) can still read it
            zq = p.inputs[0]
            readers = [n for n in graph_nodes(self) if any(t.guid == zq.guid for t in n.inputs)]
            if len(readers) == 1:
                rearm = producer_of(zq, graph_nodes(self)).info["buf"]
        self._add_node("allreduce_send", (num_tasks or p.grid[0] * p.grid[1] * p.grid[2], 1, 1), block_dim, [input, output],
                       [(-1, -1, -1)] * 2, [W, input.dim(0) // T, int(fx)],
                       out_buffer=lambda n: (GPUS * T * W * 2, 0xFF, True), exchange=True, buf_slots=[rearm],
                       cost_inputs=[0] if slots_src else [])   # slots: adds the GEMM's K parts

    def sum_rmsnorm_layer(
        self,
        input: DTensor,         # R as sent (allreduce_send's output, bf16)
        gamma: DTensor,         # RMSNorm weight [L] bf16
        output: DTensor,        # Rn [T, L] bf16
        recompute: bool = False,
        eps: float = 1e-5,
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (x, y): part x of R's columns for token y (1, 2 or 4 parts: the compiler picks): add R over the GPUs, RMSNorm.
        The tasks of a token need the sum of squares of the whole row. Default: they run at the same time on different SMs and
        swap their sums through a scratch buffer, ss_part (params [0, eps]); with 2 parts the compiler may put the pair on one cluster,
        where they swap in shared memory (params [2, eps], compile_plan). recompute: each task adds the squares of the whole row
        itself (params [1, eps]; no swap, so no rule on where the tasks run). eps: as its fp32 bits (float_bits)."""
        T, L = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("sum_rmsnorm_layer", input=(input, bfloat16), gamma=(gamma, bfloat16), output=(output, bfloat16))
        assert gamma.dim(0) == L and L % 64 == 0 and L // 16 <= 256   # tasks/sum_rmsnorm.cuh rn_threads
        e = float_bits(eps)
        self._add_node("sum_rmsnorm", (4, T, 1), block_dim, [input, gamma, output],
                       [(-1, -1, -1), (-1, -1, -1), (1, 0, -1)], [1 if recompute else 0, e],
                       changeable_grid_dims={0: (L // 4, 1, 4)},   # whole quarters: 1, 2 or 4 tasks per token
                       concurrent_along_axis=None if recompute else 0, cluster_pair_params=None if recompute else [2, e],
                       out_buffer=lambda n: (T * L * 2, 0xFF, False),   # Rn bf16, polled by every latent_up task of its columns
                       buf_slots=[self._tensor_slot(gamma),   # ss_part: read in mode 0 only
                                  self._scratch("sum_rmsnorm.ss_part", lambda n: T * 4 * 4 if n.params[0] == 0 else 0, 0xFF)])

    def sum_gpus_layer(
        self,
        input: DTensor,         # S as sent (allreduce_send's output, bf16)
        output: DTensor,        # Ssum [T, H] bf16
        parts: int = 8,         # tasks per token, each H / parts columns
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (x, y): part x of S for token y: add S over the GPUs."""
        T, H = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("sum_gpus_layer", input=(input, bfloat16), output=(output, bfloat16))
        assert H % (8 * parts) == 0 and H // parts // 8 <= 256   # tasks/sum_gpus.cuh: one 8-column vector per thread of a part
        self._add_node("sum_gpus", (parts, T, 1), block_dim, [input, output], [(-1, -1, -1), (1, 0, -1)], [],
                       out_buffer=lambda n: (T * H * 2, 0xFF, True))   # Ssum bf16, polled and re-armed by residual_add

    def sum_send_layer(
        self,
        input: DTensor,         # [T, H] fp32: a gemm_tile node's output in slots (its K parts), its rows split over the GPUs
        output: DTensor,        # o [T, H] bf16: each GPU sends its own rows to every GPU
        slices: int = 14,       # tasks per row block, each 128 / slices of the block's 128 16-B vectors
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (x, y): row block x (this GPU's blocks, as its producer's), slice y of `slices` of the block's vectors: adds the K
        parts, sends to every GPU."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        assert p is not None and p.name == "gemm_tile" and p.params[0] == COMBINE["slots"] and p.info["rows_split_over_gpus"], \
            "sum_send_layer: the input is a gemm_tile node's output in slots, its rows split over the GPUs"
        T, H = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("sum_send_layer", input=(input, float32), output=(output, bfloat16))
        assert (output.dim(0), output.dim(1)) == (T, H) and H % (128 * self.num_gpus) == 0
        # at most MAX_SUM_PARTS K parts: the producer's tasks take at least K / 128 / MAX_SUM_PARTS pieces of K
        spec = p.info["changeable_grid_dims"].get(1)
        if spec is not None:
            unit, lo, hi = (spec, 1, None) if isinstance(spec, int) else tuple(spec)
            p.info["changeable_grid_dims"][1] = (unit, max(lo, -(-(p.inputs[0].dim(1) // unit) // MAX_SUM_PARTS)), hi)
        assert p.grid[1] <= MAX_SUM_PARTS, f"sum_send_layer: the producer has {p.grid[1]} K parts, at most {MAX_SUM_PARTS}"
        assert 1 <= slices <= 128   # tasks/sum_send.cuh
        self._add_node("sum_send", (H // 128, slices, 1), block_dim, [input, output],
                       [(1, -1, -1), (1, -1, -1)], [], rows_split_over_gpus=True,
                       out_buffer=lambda n: (T * H * 2, 0xFF, True), exchange=True,   # [GPUS][T][H / GPUS] bf16
                       cost_inputs=[0])   # adds the GEMM's K parts

    def residual_add_layer(
        self,
        addend: DTensor,        # S [T, H] bf16, sum_gpus's output buffer, or allreduce_send's (S lands here: no sum_gpus node)
        *,                      # the other arguments by keyword
        input: DTensor = None,  # o [T, H] bf16: this GPU's part, sent by sum_send (every GPU's part arrives through the exchange region),
                                # or a second sum_gpus node's output (GLM-5.3: the routed sum), or with S from allreduce_send, a
                                # second allreduce_send node's output. None: one sum, as in an attention layer
        residual: DTensor,      # [T, H] bf16 (a graph input)
        output: DTensor,        # y [T, H] bf16
        counted: bool = False,  # one counter add per task after its stores (a row_rmsnorm node waits, then reads h32)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task x of the SMs: slice x of y = bf16(bf16(input + addend) + residual), or y = bf16(addend + residual) with no
        input. Sums from allreduce_send are added over the GPUs here, each rounded to bf16 as sum_gpus stores it (the same y
        as with sum_gpus nodes). The residual is a graph input (it may be y's own memory: each value is read before it is
        written, by the same thread). params = [H]. buf_slots: [residual, output]."""
        T, H = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("residual_add_layer", addend=(addend, bfloat16), residual=(residual, bfloat16), output=(output, bfloat16),
                     **({"input": (input, bfloat16)} if input is not None else {}))
        assert (residual.dim(0), residual.dim(1)) == (T, H) and H % (8 * self.num_gpus) == 0
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        a = producer_of(addend, nodes)
        if a is None or a.name not in ("sum_gpus", "allreduce_send"):
            raise ValueError("residual_add_layer: the addend from sum_gpus or allreduce_send")
        if input is not None:
            o = producer_of(input, nodes)
            srcs = ("allreduce_send",) if a.name == "allreduce_send" else ("sum_send", "sum_gpus")
            if o is None or o.name not in srcs:
                raise ValueError(f"residual_add_layer: with the addend from {a.name}, the input from {' or '.join(srcs)}")
        if producer_of(residual, nodes) is not None:
            raise ValueError("residual_add_layer: the residual must be a graph input")
        tensors = [addend, residual, output] if input is None else [addend, input, residual, output]
        slots = [self._tensor_slot(residual), self._tensor_slot(output)]
        if counted:   # y before its bf16 rounding, fp32 [T, H]: row_rmsnorm norms it (as SGLang's fused add + RMSNorm)
            slots.append(self._scratch("residual_add.h32", T * H * 4))
        self._add_node("residual_add", (self._num_sms(), 1, 1), block_dim, tensors, [(-1, -1, -1)] * len(tensors), [H],
                       counters=1 if counted else 0, buf_slots=slots)

    def row_rmsnorm_layer(
        self,
        input: DTensor,         # y [T, H] bf16, a counted residual_add node's output
        gamma: DTensor,         # RMSNorm weight [H] bf16 (a graph input)
        output: DTensor,        # [T, H] bf16 (a graph input: the next sublayer's x)
        eps: float = 1e-5,
        parts: int = 4,         # tasks per token, each writes H / parts columns (and reads the whole row)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (q, t): the RMSNorm of token t, columns [q H / parts, (q + 1) H / parts): out = bf16(h rstd gamma).
        h is the sum of the residual_add node before its bf16 rounding (the h32 scratch of the node). The task waits
        until every task of the residual_add node is counted (tasks/row_rmsnorm.cuh). params = [H, eps bits].
        buf_slots: [h32, gamma, output]. The node is the norm of a fused add + RMSNorm between two sublayers. It runs
        in the kernel of the first sublayer."""
        from .compiler import graph_nodes, producer_of
        T, H = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("row_rmsnorm_layer", input=(input, bfloat16), gamma=(gamma, bfloat16), output=(output, bfloat16))
        assert (input.dim(0), input.dim(1)) == (T, H) and gamma.dim(0) == H and H % (8 * parts) == 0 and parts in (1, 2, 4)
        ra = producer_of(input, graph_nodes(self))
        if ra is None or ra.name != "residual_add" or ra.info["counter"] < 0:
            raise ValueError("row_rmsnorm_layer: the input must be a residual_add node's output with counted=True")
        if producer_of(gamma, graph_nodes(self)) is not None or producer_of(output, graph_nodes(self)) is not None:
            raise ValueError("row_rmsnorm_layer: gamma and the output are graph inputs")
        self._add_node("row_rmsnorm", (parts, T, 1), block_dim, [input, output], [(-1, -1, -1), (1, 0, -1)],
                       [H, float_bits(eps)],
                       buf_slots=[self._scratch_slot(ra, "residual_add.h32"), self._tensor_slot(gamma), self._tensor_slot(output)])

    def _producer(self, layer: str, tensor: DTensor, names: tuple, allow_none: bool = False):
        """Return the node that writes `tensor`. Raise ValueError if the name of that node is not in `names`. With
        allow_none, a graph input (no node writes it) gives None instead of an error."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(tensor, graph_nodes(self))
        if (p is None and not allow_none) or (p is not None and p.name not in names):
            raise ValueError(f"{layer}: the input must be the output of a {' or '.join(names)} node"
                             + (", or a graph input" if allow_none else ""))
        return p

    def _fx_producer(self, layer: str, tensor: DTensor):
        """Return the COMBINE_ADD GEMM node (gemm_tile or scaled_gemm_tile) that writes `tensor` (int64 fixed point [T, N])."""
        p = self._producer(layer, tensor, ("gemm_tile", "scaled_gemm_tile"))
        if p.params[0] != COMBINE["add"]:
            raise ValueError(f"{layer}: the input must be the output of a GEMM node with combine='add'")
        return p

    def _scratch_slot(self, node, name: str) -> int:
        """Return the buffer slot of the scratch buffer `name` of `node` (_scratch)."""
        for i, b in enumerate(self._bufs):
            if b["kind"] == "scratch" and b["name"] == name and b.get("node") == node.graph_idx:
                return i
        raise ValueError(f"node {node.graph_idx} ({node.name}) has no scratch buffer {name}")

    def dsa_q_norm_quant_layer(
        self,
        qkva: DTensor,      # the fused A projection [T, N] int64 fixed point: q_a in columns [0, QL), then kv_a
        gamma: DTensor,     # q_a_layernorm weight [QL] fp32 (QL = q_lora_rank: 2048, or 1536 in GLM-5.3-Flash)
        output: DTensor,    # z_q [T, QL] e4m3 bytes (uint8): q_c quantized, as a group_quant node writes it; or q_c [T, QL]
                            # bf16 itself (GLM-5.3-Flash: the input of its bf16 indexer wq_b, a gemm_tile)
        eps: float = 1e-5,
        ue8m0: bool = False,    # the scales rounded up to powers of two (group_quant_layer's ue8m0)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the MLA q_a_layernorm with the quantization of its output (tasks/dsa_q_norm_quant.cuh). Task t is token t:
        q_c = bf16(RMSNorm(bf16(q_a)) * gamma), computed in fp32. Then z_q = e4m3(q_c / s) with one scale for each 128
        columns (s = max(amax, 1e-10) / 448, as group_quant). The output is in the exchange region in the zq32 layout
        (z_q, then the scales [QL / 128][T]). scaled_gemm_tile reads it after the counter. A reader that polls 16-byte
        units (scaled_moe_experts) must not read it. Thus the host does not fill the buffer with 0xFF before a launch.
        A bf16 output: the node writes q_c [T, QL] bf16 to its own buffer instead (a gemm_tile reads it after the counter).
        params = [QL, eps bits, 1 if the output is bf16 else 0[, 1: ue8m0]]. buf_slots: [gamma]. One counter: the count of
        the tasks."""
        self._fx_producer("dsa_q_norm_quant_layer", qkva)
        T, QL = self._tokens(output.dim(0)), output.dim(1)
        bf = output.dtype == bfloat16
        assert not (bf and ue8m0), "dsa_q_norm_quant_layer: ue8m0 scales of an e4m3 output"
        self._dtypes("dsa_q_norm_quant_layer", qkva=(qkva, int64), gamma=(gamma, float32),
                     output=(output, bfloat16 if bf else uint8))
        assert QL in (1536, 2048) and QL <= qkva.dim(1) and gamma.dim(0) == QL
        self._add_node("dsa_q_norm_quant", (T, 1, 1), block_dim, [qkva, output], [(-1, -1, -1), (0, -1, -1)],
                       [QL, float_bits(eps), int(bf)] + ([1] if ue8m0 else []),
                       out_buffer=lambda n: (T * QL * 2, -1, False) if bf else (zq32_bytes(T, QL), -1, False),
                       exchange=not bf, counters=1,
                       buf_slots=[self._tensor_slot(gamma)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_kv_write_layer(
        self,
        qkva: DTensor,          # the fused A projection [T, N] int64 fixed point: kv_c in columns [kv0, kv0 + 512), k_pe after
        gamma: DTensor,         # kv_a_layernorm weight [512] fp32
        cos_sin: DTensor,       # the RoPE table [positions, 64] bf16 (cos 32, then sin 32); None with rope = 0
        seq_lens: DTensor,      # [T] int32: the token of this step is at position seq_lens - 1 (<= 0: an idle slot)
        block_table: DTensor,   # [T, MAXP] int32
        cache: DTensor,         # the latent cache [pages x page, 512 + rope] bf16 (a graph input that the node writes in place)
        kv0: int,               # the first kv_c column of qkva (q_lora_rank)
        page: int = 64,
        eps: float = 1e-5,
        rope: int = 64,         # qk_rope_head_dim: 64, or 0 (GLM-5.3-Flash: no k_pe, rows of 512)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the latent cache write (tasks/dsa_kv_write.cuh). Task t writes the cache row of position seq_lens[t] - 1:
        [bf16(RMSNorm(kv_c) * gamma) | bf16(RoPE(k_pe))]. params = [kv0, page, MAXP, eps bits, rope]. buf_slots: [gamma, cos_sin
        (seq_lens in its place with rope = 0: not read), seq_lens, block_table, cache]. One counter: the count of the tasks."""
        self._fx_producer("dsa_kv_write_layer", qkva)
        T = self._tokens(qkva.dim(0))
        assert rope in (0, 64) and (cos_sin is None) == (rope == 0)
        self._dtypes("dsa_kv_write_layer", qkva=(qkva, int64), gamma=(gamma, float32), seq_lens=(seq_lens, int32),
                     block_table=(block_table, int32), cache=(cache, bfloat16),
                     **({"cos_sin": (cos_sin, bfloat16)} if rope else {}))
        assert kv0 + 512 + rope <= qkva.dim(1) and gamma.dim(0) == 512 and cache.dim(1) == 512 + rope
        assert cache.dim(0) % page == 0 and seq_lens.dim(0) == T and block_table.dim(0) == T
        assert rope == 0 or cos_sin.dim(1) == 64
        self._add_node("dsa_kv_write", (T, 1, 1), block_dim, [qkva, cache], [(-1, -1, -1), (-1, -1, -1)],
                       [kv0, page, block_table.dim(1), float_bits(eps), rope], counters=1,
                       buf_slots=[self._tensor_slot(gamma), self._tensor_slot(cos_sin if rope else seq_lens),
                                  self._tensor_slot(seq_lens), self._tensor_slot(block_table), self._tensor_slot(cache)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_index_k_write_layer(
        self,
        kw: DTensor,            # the indexer projection x [wk | weights_proj]^T [T, N] int64 fixed point (k: columns [0, 128))
        k_norm_weight: DTensor,  # [128] fp32
        k_norm_bias: DTensor,    # [128] fp32
        cos_sin: DTensor, seq_lens: DTensor, block_table: DTensor,
        index_cache: DTensor,   # [pages, page x 132] uint8 (a graph input that the node writes in place)
        page: int = 64,
        eps: float = 1e-6,
        key_scale: str = "ue8m0",   # the scale format of the cache: "ue8m0" (vLLM) or "fp32" (SGLang's index-K pool)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the indexer key write (tasks/dsa_index_k_write.cuh). Task t writes the key of position seq_lens[t] - 1.
        The task applies LayerNorm to the 128 dims and RoPE to dims [0, 64). Then it quantizes the key to e4m3 with one scale
        per key (key_scale: a UE8M0 power of two, or SGLang's fp32 max(1e-4, amax) / 448 of the bf16-rounded key) and writes
        it in the index-cache page layout. dsa_index_score reads the same format. params = [page, MAXP, eps bits], then 1 for
        "fp32". buf_slots: [k_norm_weight, k_norm_bias, cos_sin, seq_lens, block_table, index_cache]. One counter: the count
        of the tasks."""
        self._fx_producer("dsa_index_k_write_layer", kw)
        T = self._tokens(kw.dim(0))
        self._dtypes("dsa_index_k_write_layer", kw=(kw, int64), k_norm_weight=(k_norm_weight, float32),
                     k_norm_bias=(k_norm_bias, float32), cos_sin=(cos_sin, bfloat16), seq_lens=(seq_lens, int32),
                     block_table=(block_table, int32), index_cache=(index_cache, uint8))
        assert page == 64 and index_cache.dim(1) == page * DSA_INDEX_KEY_BYTES and kw.dim(1) >= 128
        self._add_node("dsa_index_k_write", (T, 1, 1), block_dim, [kw, index_cache], [(-1, -1, -1), (-1, -1, -1)],
                       [page, block_table.dim(1), float_bits(eps)] + {"ue8m0": [], "fp32": [1]}[key_scale], counters=1,
                       buf_slots=[self._tensor_slot(k_norm_weight), self._tensor_slot(k_norm_bias), self._tensor_slot(cos_sin),
                                  self._tensor_slot(seq_lens), self._tensor_slot(block_table), self._tensor_slot(index_cache)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_kpool_update_layer(
        self,
        kw: DTensor,            # the indexer projection x [wk | gate | weights_proj]^T [T, N] int64 fixed point (k: columns
                                # [0, 128), the compress gate: [128, 256))
        k_norm_weight: DTensor,  # [128] fp32
        k_norm_bias: DTensor,   # [128] fp32
        ape: DTensor,           # index_kpool_compress_ape [4, 128] fp32
        seq_lens: DTensor,
        req_slots: DTensor,     # [T] int64: the tail row of each token's request (SGLang: req_pool_indices; < 0: idle)
        pooled_block_table: DTensor,   # [T, MAXPP] int32: page of each 64 pools (SGLang: pooled_real_page_table)
        tail_k: DTensor,        # [R, RING, 128] bf16: each request's last keys (slot = position % RING), written in place
        tail_score: DTensor,    # [R, RING, 128] bf16: their compress gates
        pooled_cache: DTensor,  # [pages, page x 132] uint8: the pooled keys, e4m3 then fp32 scales (written in place)
        page: int = 64,
        eps: float = 1e-6,
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the pooled indexer key update of GLM-5.3-Flash (tasks/dsa_kpool_update.cuh, SGLang's
        kpool_decode_update_and_maybe_write_cache). Task t: k = LayerNorm(k) (bf16); at position p = seq_lens[t] - 1 with
        p % 4 = 3, the pool p / 4 (the tail's 3 earlier keys and this one) -> the pooled cache; then (k, gate) -> tail slot
        p % RING. params = [page, MAXPP, RING, eps bits]. buf_slots: [k_norm_weight, k_norm_bias, ape, seq_lens,
        req_slots, pooled_block_table, tail_k, tail_score, pooled_cache]. One counter: the count of the tasks."""
        self._fx_producer("dsa_kpool_update_layer", kw)
        T = self._tokens(kw.dim(0))
        self._dtypes("dsa_kpool_update_layer", kw=(kw, int64), k_norm_weight=(k_norm_weight, float32),
                     k_norm_bias=(k_norm_bias, float32), ape=(ape, float32), seq_lens=(seq_lens, int32),
                     req_slots=(req_slots, int64), pooled_block_table=(pooled_block_table, int32),
                     tail_k=(tail_k, bfloat16), tail_score=(tail_score, bfloat16), pooled_cache=(pooled_cache, uint8))
        RING = tail_k.dim(1)
        assert page == 64 and pooled_cache.dim(1) == page * DSA_INDEX_KEY_BYTES and kw.dim(1) >= 256
        assert (ape.dim(0), ape.dim(1)) == (4, 128) and RING >= 4 and tail_k.dim(2) == 128
        assert tuple(tail_score.dim(i) for i in range(3)) == tuple(tail_k.dim(i) for i in range(3))
        assert seq_lens.dim(0) == T and req_slots.dim(0) == T and pooled_block_table.dim(0) == T
        self._add_node("dsa_kpool_update", (T, 1, 1), block_dim, [kw, pooled_cache], [(-1, -1, -1), (-1, -1, -1)],
                       [page, pooled_block_table.dim(1), RING, float_bits(eps)], counters=1,
                       buf_slots=[self._tensor_slot(k_norm_weight), self._tensor_slot(k_norm_bias), self._tensor_slot(ape),
                                  self._tensor_slot(seq_lens), self._tensor_slot(req_slots),
                                  self._tensor_slot(pooled_block_table), self._tensor_slot(tail_k),
                                  self._tensor_slot(tail_score), self._tensor_slot(pooled_cache)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_q_absorb_layer(
        self,
        qb: DTensor,            # q_b [T, NH x (NOPE + ROPE)] int64 fixed point (for each head: NOPE nope, then ROPE rope;
                                # GLM-5.3: 192 + 64, GLM-5.3-Flash: 256 + 0)
        w_uk: DTensor,          # W_UK [NH, NOPE, 512] bf16 (from kv_b_proj, dequantized)
        cos_sin: DTensor,       # the RoPE table (None with ROPE = 0)
        seq_lens: DTensor,
        output: DTensor,        # q [T, NH, 512 + ROPE] bf16 (the sparse_mla query)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the absorbed query (tasks/dsa_q_absorb.cuh). Task (h * 4 + cb) * TH + th computes latent columns
        [128 cb, 128 cb + 128) of head h for the tokens of group th. The grid is NH * 4 (TH 1: all tokens), or NH * 8
        from a plan (TH 2, T >= 16: half of the tokens, so each task reads q_nope of half of the tokens); at T = 64 with
        ROPE = 64 a plan may also give y = 2 token tiles (NH * 8 x 2: tasks of 16 tokens). With
        ROPE = 64, the 4 tasks of a head and token group also write the rotated q_pe (of the tokens t with
        t % 4 == cb) at position seq_lens[t] - 1: cos_sin must have at least max(seq_lens) rows.
        params = [NH, NOPE, ROPE]. buf_slots: [w_uk, cos_sin (seq_lens in its place with ROPE = 0: not read),
        seq_lens]. One counter: the count of the tasks."""
        self._fx_producer("dsa_q_absorb_layer", qb)
        T, NH, NOPE = self._tokens(qb.dim(0)), w_uk.dim(0), w_uk.dim(1)
        ROPE = qb.dim(1) // NH - NOPE
        assert qb.dim(1) % NH == 0 and ROPE in (0, 64) and NOPE % 64 == 0 and (cos_sin is None) == (ROPE == 0)
        self._dtypes("dsa_q_absorb_layer", qb=(qb, int64), w_uk=(w_uk, bfloat16), seq_lens=(seq_lens, int32),
                     output=(output, bfloat16), **({"cos_sin": (cos_sin, bfloat16)} if ROPE else {}))
        assert w_uk.dim(2) == 512 and (output.dim(0), output.dim(1), output.dim(2)) == (T, NH, 512 + ROPE)
        # (T = 64: each task half the tokens, NH x 8 tasks: 64 tasks of all 64 tokens left more than half the SMs idle)
        self._add_node("dsa_q_absorb", (NH * 4, 2 if T == 64 and ROPE == 0 else 1, 1), block_dim, [qb, output],
                       [(-1, -1, -1), (-1, -1, -1)],
                       [NH, NOPE, ROPE], out_buffer=lambda n: (T * NH * (512 + ROPE) * 2, -1, False), counters=1,
                       # NH * 4 or NH * 8 tasks; T = 64 (GLM-5.3, ROPE 64): also the token tiles y, 1 or 2 (a plan's
                       # [NH * 8, 2]: tasks of 16 tokens)
                       changeable_grid_dims={**({0: (1, 1, 2, NH * 8)} if T >= 16 else {}),
                                             **({1: (1, 1, None, 2)} if T == 64 and ROPE == 64 else {})},
                       buf_slots=[self._tensor_slot(w_uk), self._tensor_slot(cos_sin if ROPE else seq_lens),
                                  self._tensor_slot(seq_lens)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_index_score_layer(
        self,
        iq: DTensor,            # wq_b(q_c) [T, 32 x 128] int64 fixed point
        kw: DTensor,            # the indexer projection (w: columns 128 + h; flash: 256 + h)
        index_cache: DTensor,   # written by dsa_index_k_write (flash: the pooled cache, by dsa_kpool_update)
        cos_sin: DTensor,       # the RoPE table (flash: None)
        seq_lens: DTensor,
        block_table: DTensor,   # [T, MAXP] int32 with MAXP x page >= MAXCTX (seq_lens <= MAXCTX; flash: of the pools)
        output: DTensor,        # scores [T, MAXCTX] fp32 (bf16 values; flash: of the pools, MAXCTX pools)
        chunks: int = 16,       # tasks per token, MAXCTX / chunks positions each (whole pages of 64, at most 16)
        page: int = 64,
        flash: bool = False,    # GLM-5.3-Flash: Hadamard q, fp32 head weights, the pooled keys (seq_lens / 4 pools)
        skip_k: int = 0,        # the TOPK of the dsa_index_topk that reads the scores: a token of at most skip_k entries
                                # (flash: pools) gets all of them, so its tasks compute no scores; 0: every token scores
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the index scores (tasks/dsa_index_score.cuh). Task (c, t) computes the scores of chunk c of the context of
        token t. The compiler can change the chunk count (grid x). Each chunk holds a whole number of 64-position pages, from 1
        to 16. A task whose chunk starts at or after the end of the context computes no scores. With skip_k > 0, the tasks
        of a token with at most skip_k entries also compute no scores (the scores of that token keep their old values). Each
        slot t must be a different request. params = [32, MAXCTX, page, MAXP, flash[, skip_k]]. buf_slots: [cos_sin, seq_lens,
        block_table, index_cache, the token histograms (a scratch buffer, zero before each launch)]. Counters: one for each
        token (its chunks)."""
        self._fx_producer("dsa_index_score_layer", iq)
        self._fx_producer("dsa_index_score_layer", kw)
        self._producer("dsa_index_score_layer", index_cache, ("dsa_kpool_update" if flash else "dsa_index_k_write",))
        T, MAXCTX = self._tokens(output.dim(0)), output.dim(1)
        assert (cos_sin is None) == flash and skip_k >= 0
        self._dtypes("dsa_index_score_layer", iq=(iq, int64), kw=(kw, int64), index_cache=(index_cache, uint8),
                     seq_lens=(seq_lens, int32), block_table=(block_table, int32), output=(output, float32),
                     **({} if flash else {"cos_sin": (cos_sin, bfloat16)}))
        assert iq.dim(1) == 32 * 128 and MAXCTX % (chunks * page) == 0 and page == 64
        assert kw.dim(1) >= (256 if flash else 128) + 32
        assert MAXCTX // chunks <= 16 * page, "at most 1024 positions in a chunk (the page slots in shared memory)"
        assert block_table.dim(1) * page >= MAXCTX, "the block table must cover MAXCTX positions (its row stride may be more)"
        # the token histograms of the high 12 bits of the score keys (dsa_index_topk reads them), zero before each launch
        hist = self._scratch("dsa_index_score.hist", T * DSA_TOPK_BINS * 4, 0)
        self._add_node("dsa_index_score", (chunks, T, 1), block_dim, [iq, kw, index_cache, output],
                       [(-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (1, 0, -1)],
                       [32, MAXCTX, page, block_table.dim(1), int(flash)] + ([skip_k] if skip_k else []),
                       changeable_grid_dims={0: (page, 1, 16)}, out_buffer=lambda n: (T * MAXCTX * 4, -1, False), counters=T,
                       buf_slots=[self._tensor_slot(seq_lens if flash else cos_sin), self._tensor_slot(seq_lens),
                                  self._tensor_slot(block_table), self._tensor_slot(index_cache), hist])

    def dsa_index_topk_layer(
        self,
        scores: DTensor,        # the dsa_index_score output [T, MAXCTX]
        seq_lens: DTensor,
        output: DTensor,        # indices [T, TOPK] int32: a graph input that the node writes in place (the next "shared"
                                # layers read it)
        unit: int = 1,          # positions per scored entry: 1, or 4 (GLM-5.3-Flash: the pools; n = seq_lens / 4)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the indexer top-k (tasks/dsa_index_topk.cuh) as two nodes. Both nodes have the grid (MAXCTX / 1024, T).
        The count node: if n > TOPK, task (c, t) writes the record of chunk c of token t. It reads the token histograms
        of the score node. If n > TOPK and chunk c has positions, it waits for all the chunks of token t (its input map
        of the scores is the whole row). buf_slots: [seq_lens, the token histograms].
        The write node: task (c, t) writes the selected positions of chunk c. If n > TOPK and chunk c has positions, it waits
        for the count tasks of token t. buf_slots: [seq_lens, output, the scores].
        The output holds the positions of the TOPK largest scores of token t in ascending order. For a shorter context, it
        holds all positions, then -1. MAXCTX is at most 32 x 1024 (one lane of a warp for each chunk record). params = [TOPK,
        MAXCTX, mode (0 count, 1 write), unit]. Counters of each node: one for each token."""
        p = self._producer("dsa_index_topk_layer", scores, ("dsa_index_score",))
        T, TOPK, MAXCTX = self._tokens(output.dim(0)), output.dim(1), scores.dim(1)
        skip_k = p.params[5] if len(p.params) > 5 else 0
        if skip_k not in (0, TOPK):   # the score tasks skip the tokens with n <= their skip_k
            raise ValueError(f"dsa_index_topk_layer: the score node has skip_k {skip_k}, this node TOPK {TOPK}")
        self._dtypes("dsa_index_topk_layer", scores=(scores, float32), seq_lens=(seq_lens, int32), output=(output, int32))
        assert 0 < TOPK <= MAXCTX and MAXCTX % DSA_TOPK_CH == 0
        assert MAXCTX <= 32 * DSA_TOPK_CH, "dsa_index_topk_layer: MAXCTX <= 32768 (the write node: a lane for each chunk)"
        CHK, REC = MAXCTX // DSA_TOPK_CH, DSA_TOPK_REC   # tasks per token; ints per chunk record
        records = self.new_tensor(dims=(T, CHK * REC), dtype=int32, name=f"dsa_index_topk.records.{len(self._static_nodes)}")
        self._add_node("dsa_index_topk", (CHK, T, 1), block_dim, [scores, records], [(-1, 0, -1), (-1, 0, -1)],
                       [TOPK, MAXCTX, 0, unit], out_buffer=lambda n: (T * CHK * REC * 4, -1, False), counters=T,
                       buf_slots=[self._tensor_slot(seq_lens), self._scratch_slot(p, "dsa_index_score.hist")])
        self._add_node("dsa_index_topk", (CHK, T, 1), block_dim, [records, output], [(-1, 0, -1), (-1, 0, -1)],
                       [TOPK, MAXCTX, 1, unit], counters=T,
                       buf_slots=[self._tensor_slot(seq_lens), self._tensor_slot(output), p.info["buf"]])   # [2]: the scores

    def sparse_mla_layer(
        self,
        q: DTensor,             # [T, NH, 512 + ROPE] bf16 (the dsa_q_absorb output; ROPE = 64, or 0 in GLM-5.3-Flash)
        cache: DTensor,         # the latent cache [pages x page, 512 + ROPE] bf16 (written by dsa_kv_write first)
        indices: DTensor,       # [T, TOPK] int32: a dsa_index_topk node's output, or a graph input (a "shared" layer)
        block_table: DTensor, seq_lens: DTensor,
        output: DTensor,        # [T, NH, 512] fp32. NOTE: this shape is not the shape of the node buffer. The tensor gives
                                # the name of the buffer. The buffer holds o [T, S, NH, 512], then lse [T, S, NH]
                                # (S = the split count after compilation). Only dsa_mla_merge (or dsa_o_absorb) reads it.
        softmax_scale: float,   # 1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)
        splits: int = 16,       # tasks per token, TOPK / splits index slots each (whole tiles of 64)
        page: int = 64,
        kpool: int = 1,         # 1: indices holds positions; 4 (GLM-5.3-Flash): pool ids (dsa_index_topk unit 4), expanded
                                # in place to their 4 positions, then the tail (the up to 3 positions after the pools)
        slots: int = None,      # kpool 4: the index slots (TOPK: >= 4 x pools + 3, whole tiles of 64 per split)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare sparse MLA decode (tasks/sparse_mla.cuh). Task (s, t) computes split s of token t for the NH heads on this
        GPU. The compiler can change the split count (grid x). Each split holds a whole number of 64-slot tiles. The output
        tensor names the node buffer: o [T, S, NH, 512], then lse [T, S, NH] (see `output`). params = [NH, TOPK, page, MAXP,
        pages, softmax scale bits, ROPE, kpool, indices columns]. buf_slots: [cache, block_table, seq_lens, indices].
        Counters: one for each token (its splits).
        With kpool 1, the tasks use these properties of indices (a dsa_index_topk node gives them; a graph input must have
        them too): the first min(seq_lens[t], TOPK) slots hold positions in ascending order, the other slots hold -1, and
        if seq_lens[t] <= TOPK, slot e holds position e. Each token t is a different request, and the step writes only
        the cache row of position seq_lens[t] - 1. Then a split with no valid slot does not wait. A token with
        seq_lens[t] <= TOPK does not read the indices. The split of a "shared" layer (indices are a graph input) can
        start its first copies before the waits."""
        self._producer("sparse_mla_layer", q, ("dsa_q_absorb",))
        self._producer("sparse_mla_layer", cache, ("dsa_kv_write",))
        self._producer("sparse_mla_layer", indices, ("dsa_index_topk",), allow_none=True)
        T, NH, NIDX = self._tokens(q.dim(0)), q.dim(1), indices.dim(1)
        TOPK = NIDX if kpool == 1 else slots
        assert kpool == 1 or (kpool == 4 and TOPK >= kpool * NIDX + kpool - 1)
        self._dtypes("sparse_mla_layer", q=(q, bfloat16), cache=(cache, bfloat16), indices=(indices, int32),
                     block_table=(block_table, int32), seq_lens=(seq_lens, int32), output=(output, float32))
        assert q.dim(2) in (512, 576) and cache.dim(1) == q.dim(2)
        assert NH <= 16 and TOPK % (64 * splits) == 0 and cache.dim(0) % page == 0
        self._add_node("sparse_mla", (splits, T, 1), block_dim, [q, cache, indices, output],
                       [(-1, -1, -1), (-1, -1, -1), (1, 0, -1) if kpool == 1 else (-1, 0, -1), (-1, 0, -1)],
                       [NH, TOPK, page, block_table.dim(1), cache.dim(0) // page, float_bits(softmax_scale), q.dim(2) - 512,
                        kpool, NIDX],
                       # TOPK: kpool 4 splits the slots, not indices; a dsa_mla_merge of G tokens a task bounds the splits
                       # (dsa_mla_merge_layer: G x splits <= 32, a lane per lse)
                       changeable_grid_dims={0: (64, 1, None, TOPK)},
                       out_buffer=lambda n: (T * n.grid[0] * NH * 513 * 4, -1, False), counters=T,
                       buf_slots=[self._tensor_slot(cache), self._tensor_slot(block_table), self._tensor_slot(seq_lens),
                                  self._tensor_slot(indices)])

    def dsa_mla_merge_layer(
        self,
        input: DTensor,         # the sparse_mla output
        output: DTensor,        # o_lat [T, NH, 512] bf16
        tokens_per_task: int = None,   # G below; None: 1, or 8 at T = 64. G > 1: even, G x the splits <= 32 (a lane per lse)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the split merge (tasks/dsa_mla_merge.cuh). Task (h, y) merges the sparse_mla splits of head h of the tokens
        [G y, G y + G): G = 1, or 8 at T = 64 (NH x 8 tasks, one round of the SMs, instead of NH x 64). With a sparse_mla node
        of kpool 1, the task reads only the splits that hold a valid slot (sparse_mla writes nothing for the others).
        params = [NH]. buf_slots: [the sparse_mla node's seq_lens] (kpool 1), else []. Counters: one for each head
        (dsa_o_absorb waits for the tasks of its head)."""
        p = self._producer("dsa_mla_merge_layer", input, ("sparse_mla",))
        T, NH = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("dsa_mla_merge_layer", input=(input, float32), output=(output, bfloat16))
        assert output.dim(2) == 512
        G = tokens_per_task or (8 if T == 64 else 1)
        assert T % G == 0 and (G == 1 or G % 2 == 0), "dsa_mla_merge_layer: whole tiles of an even number of tokens (or 1)"
        if G > 1:   # G x the splits <= 32 (a lane per lse): the splits' fewest tiles, for the compiler too
            assert G * p.grid[0] <= 32, f"dsa_mla_merge_layer: {G} tokens a task need at most {32 // G} sparse_mla splits"
            unit, _, hi, length = p.info["changeable_grid_dims"][0]
            p.info["changeable_grid_dims"][0] = (unit, -(-length * G // (32 * unit)), hi, length)
        self._add_node("dsa_mla_merge", (NH, T // G, 1), block_dim, [input, output], [(-1, 0, -1), (1, 0, -1)], [NH],
                       out_buffer=lambda n: (T * NH * 512 * 2, -1, False), counters=NH,
                       buf_slots=[p.info["buf_slots"][2]] if p.params[7] == 1 else [])   # sparse_mla's seq_lens

    def dsa_o_absorb_layer(
        self,
        input: DTensor,         # o_lat [T, NH, 512] bf16 (the dsa_mla_merge output), or the sparse_mla output (no merge node)
        w_uv: DTensor,          # W_UV [NH, 512, 256] bf16 (from kv_b_proj, dequantized)
        output: DTensor,        # v [T, NH x 256] bf16 (the o_proj input, through group_quant)
        o_lat: DTensor = None,  # with the sparse_mla output: o_lat [T, NH, 512] bf16, the merged splits as a graph tensor
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the value up-projection (tasks/dsa_o_absorb.cuh). Task h * 4 + cb computes value columns [64 cb, 64 cb + 64)
        of head h for all tokens. params = [NH]. buf_slots: [w_uv]. One counter: the count of the tasks. With the sparse_mla
        output as input, each task merges its head's splits itself (dsa_mla_merge's math; task cb 0 also writes o_lat):
        params = [NH, 1], buf_slots: [w_uv, o_lat]."""
        merge = self._producer("dsa_o_absorb_layer", input, ("dsa_mla_merge", "sparse_mla")).name == "sparse_mla"
        T, NH = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("dsa_o_absorb_layer", input=(input, float32 if merge else bfloat16), w_uv=(w_uv, bfloat16),
                     output=(output, bfloat16))
        assert (w_uv.dim(0), w_uv.dim(1), w_uv.dim(2)) == (NH, 512, 256) and output.dim(1) == NH * 256
        assert merge == (o_lat is not None), "dsa_o_absorb_layer: o_lat with (and only with) the sparse_mla output"
        bufs = [self._tensor_slot(w_uv)]
        if merge:
            self._dtypes("dsa_o_absorb_layer", o_lat=(o_lat, bfloat16))
            bufs.append(self._tensor_slot(o_lat))
        self._add_node("dsa_o_absorb", (NH * 4, 2 if T == 64 else 1, 1), block_dim, [input, output],   # (as dsa_q_absorb)
                       [(-1, -1, -1), (-1, -1, -1)],
                       [NH, 1] if merge else [NH], out_buffer=lambda n: (T * NH * 256 * 2, -1, False), counters=1,
                       buf_slots=bufs)

    # ---- GLM-5.3-Flash: mHC (tasks/hc_post_mix.cuh, hc_pre.cuh, hc_post.cuh) and KDA (tasks/kda_decode.cuh). The residual is
    # HC streams [T, HC H] (bf16, stream i = columns [i H, i H + H)); a sublayer's body -> a gemm_tile -> allreduce_send ->
    # hc_post_mix (its mHC post and the next sublayer's mixes) -> hc_pre (the next sublayer's pre), or -> hc_post.
    def hc_pre_layer(
        self,
        mix: DTensor,           # an hc_post_mix node's mixes
        residual: DTensor,      # [T, HC H] bf16, the same streams
        hc_small: DTensor,      # fp32 [>= NMIX + 3]: hc_*_base [NMIX], then hc_*_scale [3]
        gamma: DTensor,         # [H] bf16: the sublayer's input RMSNorm weight
        output: DTensor,        # x [T, H] bf16: the sublayer's input
        export: tuple,          # (h_post [T, HC], h_res [T, HC HC]) fp32 graph tensors: post and comb finished into them
        rms_eps: float = 1e-5, hc_eps: float = 1e-6, norm_eps: float = 1e-5, post_mult: float = 2.0,
        sinkhorn_iters: int = 20,
        block_dim: tuple = (256, 1, 1),
    ):
        """Tasks (t, 0) and (t, 1) of token t: pre / post / comb from the mixes, x = RMSNorm(sum_i pre_i R_i) gamma (SGLang's
        fused norm) by task (t, 0) into its buffer (a graph tensor output binds it), post and comb (Sinkhorn) finished by
        task (t, 1) into export's two graph tensors (SGLang's MHCState h_post, h_res: the sublayer's post runs after the
        layer, in a serving framework); its counter counts its 2 T tasks. Streams from hc_post_mix in this layer: the tasks
        wait for all of its tasks."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(mix, graph_nodes(self))
        if p is None or p.name != "hc_post_mix":
            raise ValueError("hc_pre_layer: mix must be an hc_post_mix node's mixes")
        HC, H, NMIX = p.params
        T = self._tokens(output.dim(0))
        assert hc_small.dim(0) >= NMIX + 3
        self._dtypes("hc_pre_layer", mix=(mix, float32), residual=(residual, bfloat16), hc_small=(hc_small, float32),
                     gamma=(gamma, bfloat16), output=(output, bfloat16))
        h_post, h_res = export
        self._dtypes("hc_pre_layer", h_post=(h_post, float32), h_res=(h_res, float32))
        assert (h_post.dim(0), h_post.dim(1), h_res.dim(0), h_res.dim(1)) == (T, HC, T, HC * HC)
        slots = [self._tensor_slot(t) for t in (residual, hc_small, gamma, h_post, h_res)]
        params = [H, float_bits(rms_eps), float_bits(hc_eps), float_bits(norm_eps), float_bits(post_mult), sinkhorn_iters]
        self._add_node("hc_pre", (T, 2, 1), block_dim, [mix, residual, output], [(0, -1, -1), (0, -1, -1), (0, -1, -1)],
                       params, out_buffer=lambda n: (T * H * 2, -1, False), counters=1,
                       cost_inputs=[0],   # adds the mixes' K parts
                       buf_slots=slots)

    def hc_post_layer(
        self,
        sent: DTensor,          # [T, H] bf16: an allreduce_send node's output (the sublayer output's partial sums)
        residual: DTensor,      # [T, HC H] bf16: the sublayer's input streams
        output: DTensor,        # [T, HC H] bf16: the new streams
        coef: tuple,            # (h_post [T, HC], h_res [T, HC HC]) fp32 graph tensors, post and comb finished (the sublayer's
                                # pre ran before the layer: SGLang's MHCState)
        parts: int = 0,         # tasks per token, each H / parts columns (a thread per 8 columns, at most 256); 0: 4, or 2
                                # when 4 T tasks are more than the SMs (T = 64: 256 tasks ran in two rounds of the SMs,
                                # the second starting ~4 us after the sums landed)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (q, t): columns [q C, q C + C) of token t: out = sum over the GPUs, R'_j = sum_i comb[i][j] R_i + post_j out.
        Counters: one per token, its Q tasks (an hc_pre of the next sublayer in this layer waits on them)."""
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        s = producer_of(sent, nodes)
        if s is None or s.name != "allreduce_send":
            raise ValueError("hc_post_layer: sent from an allreduce_send node")
        T, H = self._tokens(sent.dim(0)), sent.dim(1)
        HC = residual.dim(1) // H
        if not parts:
            parts = 2 if 4 * T > self._num_sms() and H // 16 <= 256 else 4
        self._dtypes("hc_post_layer", sent=(sent, bfloat16), residual=(residual, bfloat16), output=(output, bfloat16))
        h_post, h_res = coef
        self._dtypes("hc_post_layer", h_post=(h_post, float32), h_res=(h_res, float32))
        assert (h_post.dim(0), h_post.dim(1), h_res.dim(0), h_res.dim(1)) == (T, HC, T, HC * HC)
        slots = [self._tensor_slot(t) for t in (residual, output, h_post, h_res)]
        self._add_node("hc_post", (parts, T, 1), block_dim, [sent, residual, h_res, output],
                       [(1, 0, -1), (-1, 0, -1), (-1, 0, -1), (-1, 0, -1)], [H, HC], counters=T, buf_slots=slots)

    def hc_post_mix_layer(
        self,
        sent: DTensor,          # [T, H] bf16: an allreduce_send node's output (the sublayer output's partial sums)
        residual: DTensor,      # [T, HC H] bf16: the sublayer's input streams
        coef: tuple,            # (h_post [T, HC], h_res [T, HC HC]) fp32 graph tensors: the sublayer's, finished
        fn: DTensor,            # [NMIX, HC H] fp32: the next sublayer's hc_*_fn
        output: DTensor,        # [T, HC H] bf16: the new streams R'
        mix: DTensor,           # [T, HC_MIX_STRIDE] fp32 (a stand-in: the buffer holds [H / 32][T][HC_MIX_STRIDE]): the
                                # partial mixes for hc_pre
        block_dim: tuple = (256, 1, 1),
    ):
        """hc_post (MODE 1) and the next sublayer's partial mixes in one task type (tasks/hc_post_mix.cuh): task s = columns
        [32 s, 32 s + 32) of every stream and token: the sum over the GPUs, R' of those columns, their partial mixes with fn
        (hc_pre adds them). params = [HC, H, NMIX]. Counter: one, every task counts
        there."""
        from .compiler import graph_nodes, producer_of
        s = producer_of(sent, graph_nodes(self))
        if s is None or s.name != "allreduce_send":
            raise ValueError("hc_post_mix_layer: sent from an allreduce_send node")
        T, H, NMIX = self._tokens(sent.dim(0)), sent.dim(1), fn.dim(0)
        HC = residual.dim(1) // H
        h_post, h_res = coef
        assert NMIX == HC * (HC + 2) and fn.dim(1) == HC * H and H % 32 == 0
        assert (h_post.dim(0), h_post.dim(1), h_res.dim(0), h_res.dim(1)) == (T, HC, T, HC * HC)
        self._dtypes("hc_post_mix_layer", sent=(sent, bfloat16), residual=(residual, bfloat16), h_post=(h_post, float32),
                     h_res=(h_res, float32), fn=(fn, float32), output=(output, bfloat16), mix=(mix, float32))
        self._add_node("hc_post_mix", (H // 32, 1, 1), block_dim, [sent, residual, h_res, fn, mix, output],
                       [(1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1)], [HC, H, NMIX],
                       out_buffer=lambda n: (n.grid[0] * T * HC_MIX_STRIDE * 4, 0xFF, False), counters=1,
                       buf_slots=[self._tensor_slot(residual), self._tensor_slot(output), self._tensor_slot(h_post),
                                  self._tensor_slot(h_res), self._tensor_slot(fn)])

    # ---- GLM-5.3-Flash KDA (tasks/kda_decode.cuh): a KDA sublayer is in_proj (a gemm_tile in slots) -> kda_decode ->
    # o_proj -> allreduce_send -> hc_post_mix -> hc_pre (the next sublayer's input).
    def kda_decode_layer(
        self,
        proj: DTensor,          # [T, NPROJ] fp32: the merged projection, a gemm_tile node's output in slots; columns
                                # [q HL D | k HL D | v HL D | b HL | f_a D | g_a D | pad]
        conv_weight: DTensor,   # [3 HL D, 4] fp32: the q | k | v short-conv weights of this GPU's heads
        f_b: DTensor,           # [HL D, D] bf16
        g_b: DTensor,           # [HL D, D] bf16
        small: DTensor,         # fp32 [>= HL D + HL + D]: dt_bias [HL D], A_log [HL], o_norm weight [D]
        conv_state: DTensor,    # [NR, 3 x 3 HL D] bf16: per state row the last 3 inputs [3][3 HL D] (oldest first; SGLang's
                                # KDA pool)
        rec_state: DTensor,     # [NS, HL D D] fp32: per state slot the [HL][V][K] recurrent state
        rows: DTensor,          # [T] int32: the state slot of each request
        output: DTensor,        # o [T, HL D] bf16 (after the gated o_norm)
        requests_per_task: int = 1,   # RP: 2 / 4 / 8 = a decode step's requests 2 / 4 / 8 per task: T / RP tasks per head,
                                      # one wave of the SMs at T = 16 / 32 / 64 (tasks/kda_decode.cuh RP); the default
                                      # grid, a plan may take RP 1, 2 or 4 (T = 64: also 8; grid x)
        lower_bound: float = -5.0, norm_eps: float = 1e-5,
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (r, h): request r, local head h (RP > 1: requests RP r .. RP r + RP - 1): short conv, gates, the delta rule
        on the state, gated RMSNorm (tasks/kda_decode.cuh); the conv window and the state are updated in place.
        params = [HL, D, lower bound, o_norm eps, 1 (the conv layout)]; RP = T / grid x."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(proj, graph_nodes(self))
        if p is None or p.name != "gemm_tile" or p.params[0] != COMBINE["slots"] or p.params[3] != 0:
            raise ValueError("kda_decode_layer: proj must be a gemm_tile node's output in slots")
        T, HLD, D = self._tokens(output.dim(0)), output.dim(1), f_b.dim(1)
        HL = HLD // D
        # the kernel indexes these by the head count and head dim: other shapes would be read silently wrong
        assert (conv_weight.dim(0), conv_weight.dim(1)) == (3 * HLD, 4)
        assert (f_b.dim(0), g_b.dim(0), g_b.dim(1)) == (HLD, HLD, D)
        assert small.dim(0) >= HLD + HL + D
        assert conv_state.dim(1) == 3 * HLD * 3 and rec_state.dim(1) == HLD * D
        slots = [conv_weight, f_b, g_b, small, conv_state, rec_state, rows]
        self._dtypes("kda_decode_layer", proj=(proj, float32), conv_weight=(conv_weight, float32), f_b=(f_b, bfloat16),
                     g_b=(g_b, bfloat16), small=(small, float32), conv_state=(conv_state, bfloat16),
                     rec_state=(rec_state, float32), rows=(rows, int32), output=(output, bfloat16))
        params = [HL, D, float_bits(lower_bound), float_bits(norm_eps), 1]   # 1: the conv layout [3][3 HL D]
        RP = requests_per_task
        if RP not in (1, 2, 4, 8) or T % RP:
            raise ValueError(f"kda_decode_layer: requests_per_task {RP}: 1, 2, 4 or 8 (one token per request)")
        self._add_node("kda_decode", (T // RP, HL, 1), block_dim, [proj, output], [(0, -1, -1), (0, 1, -1)], params,
                       # o, 0xFF before each launch, written in whole 16-B stores: the o_proj GEMM waits for all tasks (its
                       # counter) or polls o (input_polled)
                       out_buffer=lambda n: (T * HLD * 2, 0xFF, False), counters=1,
                       # a decode step: 1 .. 4 requests per task (T = 64: .. 8)
                       changeable_grid_dims={0: (1, 1, 8 if T == 64 else 4)},
                       cost_inputs=[0],   # adds the projection's K parts
                       buf_slots=[self._tensor_slot(t) for t in slots])

    # ---- GPT-OSS task bodies run by the static megakernel ----
    def _gpt_oss_node(self, name: str, grid: tuple, tensors: list, params: list, block_dim: tuple):
        """An gpt_oss_* node whose task body reads and writes every tensor by pointer: tensors = its inputs, then its outputs (one;
        gpt_oss_gate four: graph.cc), None for an optional input left out (buffer slot -1), each in its buffer slots in that order;
        one counter its consumers wait on.
        The tasks' slices of the tensors are the body's to compute (the input maps cut nothing)."""
        present = [t for t in tensors if t is not None]
        self._add_node(name, grid, block_dim, present, [(-1, -1, -1)] * len(present), params, counters=1,
                       buf_slots=[self._tensor_slot(t) if t is not None else -1 for t in tensors])

    def gpt_oss_rmsnorm_layer(self, input: DTensor, weight: DTensor, output: DTensor, eps: float,
                           block_dim: tuple = (256, 1, 1)):
        """RMSNorm of each token, bf16 in and out: task x = row x. params = [H, eps bits]."""
        T, H = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("gpt_oss_rmsnorm_layer", input=(input, bfloat16), weight=(weight, bfloat16), output=(output, bfloat16))
        self._gpt_oss_node("gpt_oss_rmsnorm", (T, 1, 1), [input, weight, output], [H, float_bits(eps)], block_dim)

    def gpt_oss_mxfp8_quant_layer(
        self,
        input: DTensor,     # h2 [T, 2880] fp16 (bf16 is also supported)
        output: DTensor,    # z_q [T, 2944] uint8; its buffer includes 23 MXFP8 scale chunks
        block_dim: tuple = (256, 1, 1),
    ):
        """Quantize GPT-OSS-120B h2 for a static MXFP4 expert task.

        One task handles 128 K values. Each group of 32 gets an E4M3 scale
        exponent `ceil_log2(amax / 448)`, clamped to [-127, 127], and a packed
        UE8M0 byte. The output buffer is E4M3 [T, 2944] followed by 23 chunks
        of 512 bytes; token t's four K32 exponents are word t / 32 of row t % 32 (the
        TCGEN05 scale layout), the other bytes zero. The final
        64 input columns are padded with zero. T must be a static bucket of
        8, 16, 32 or 64. An input produced earlier in this graph is waited on via
        its completion counter; an exchange-buffer input is rejected.
        """
        from .compiler import graph_nodes, producer_of

        T, L = self._tokens(input.dim(0)), input.dim(1)
        PAD = 2944
        if T not in (8, 16, 32, 64):
            raise ValueError(
                "gpt_oss_mxfp8_quant_layer: GPT-OSS token bucket must be 8, 16, 32 or 64"
            )
        if input.dtype not in (float16, bfloat16):
            self._dtypes("gpt_oss_mxfp8_quant_layer", input=(input, float16))
        self._dtypes("gpt_oss_mxfp8_quant_layer", output=(output, uint8))
        assert input.num_dims == 2 and L == 2880
        assert (output.dim(0), output.dim(1)) == (T, PAD)
        p = producer_of(input, graph_nodes(self))
        if p is not None and p.info["exchange"]:
            raise ValueError(
                "gpt_oss_mxfp8_quant_layer: h2 cannot be read from an exchange buffer"
            )
        if p is not None and p.info["counter"] < 0:
            raise ValueError(
                f"gpt_oss_mxfp8_quant_layer: h2 producer {p.name} has no completion counter"
            )
        input_slot = (
            -1 if p is not None and p.info["buf"] >= 0 else self._tensor_slot(input)
        )
        self._add_node(
            "gpt_oss_mxfp8_quant",
            (PAD // 128, 1, 1),
            block_dim,
            [input, output],
            [(1, -1, -1) if p is None else (-1, -1, -1), (1, -1, -1)],
            [L, PAD, int(input.dtype == float16)],
            out_buffer=lambda n: (zq_bytes(T, PAD), 0xFF, False),
            exchange=True,
            counters=1,
            buf_slots=[input_slot],
        )

    def gpt_oss_moe_experts_layer(
        self,
        z_q: DTensor, routing: DTensor, topk_w: DTensor, x1: DTensor,
        w13: DTensor, w13_scales: DTensor, w2: DTensor, w2_scales: DTensor,
        b13: DTensor, b2: DTensor, output: DTensor,
        block_dim: tuple = (256, 1, 1),
    ):
        """Run GPT-OSS-120B MXFP8 x MXFP4 experts as one static MPK node.

        The task consumes the exchange-buffer output of
        gpt_oss_mxfp8_quant_layer and rank-coded routing from gpt_oss_gate_layer.
        The padded MXFP4 banks use 128x128 TMA tiles and 512-byte TCGEN05
        scale chunks. It writes the final BF16 residual sum directly to output.
        """
        from .compiler import graph_nodes, producer_of

        T, K = self._tokens(z_q.dim(0)), topk_w.dim(1)
        E, L, PAD = routing.dim(0), output.dim(1), 2944
        self._dtypes(
            "gpt_oss_moe_experts_layer", z_q=(z_q, uint8), routing=(routing, int32),
            topk_w=(topk_w, float32), x1=(x1, bfloat16),
            w13=(w13, uint8), w13_scales=(w13_scales, uint8),
            w2=(w2, uint8), w2_scales=(w2_scales, uint8),
            b13=(b13, bfloat16), b2=(b2, bfloat16), output=(output, bfloat16))
        if T not in (8, 16, 32, 64) or (K, E, L, PAD) != (4, 128, 2880, 2944):
            raise ValueError(
                "gpt_oss_moe_experts_layer: this static task requires T in (8, 16, 32, 64), K=4, "
                "E=128, hidden=2880, padded width=2944"
            )
        dims = lambda t: tuple(t.dim(i) for i in range(t.num_dims))
        if dims(z_q) != (T, PAD) or dims(routing) != (E, T) or dims(topk_w) != (T, K):
            raise ValueError("gpt_oss_moe_experts_layer: activation or routing shape mismatch")
        if dims(x1) != (T, L) or dims(output) != (T, L):
            raise ValueError("gpt_oss_moe_experts_layer: residual/output must be [T,2880]")
        w13_tiles, w2_tiles, k_tiles = PAD // 64, PAD // 128, PAD // 128
        if (dims(w13), dims(w13_scales), dims(w2), dims(w2_scales)) != (
            (E, w13_tiles, k_tiles, 8192), (E, w13_tiles, k_tiles, 512),
            (E, w2_tiles, k_tiles, 8192), (E, w2_tiles, k_tiles, 512),
        ):
            raise ValueError("gpt_oss_moe_experts_layer: TMA weight bank shape/layout mismatch")
        if dims(b13) != (E, 2 * PAD) or dims(b2) != (E, PAD):
            raise ValueError("gpt_oss_moe_experts_layer: expected padded gate/up and down biases")

        nodes = graph_nodes(self)
        zq_node = producer_of(z_q, nodes)
        if zq_node is None or zq_node.name not in ("gpt_oss_mxfp8_quant", "gpt_oss_gate") or not zq_node.info["exchange"]:
            raise ValueError("gpt_oss_moe_experts_layer: z_q must come from the GPT-OSS MXFP8 quantizer or "
                             "gpt_oss_gate_layer(z_q=True)")
        route = producer_of(routing, nodes)
        if route is None or route.name != "gpt_oss_gate":
            raise ValueError("gpt_oss_moe_experts_layer: routing must come from gpt_oss_gate_layer")
        if any(producer_of(t, nodes) is not route for t in (topk_w, x1)):
            raise ValueError("gpt_oss_moe_experts_layer: routing, top-k weights and residual must share gpt_oss_gate")
        if producer_of(output, nodes) is not None:
            raise ValueError("gpt_oss_moe_experts_layer: output must be a graph input tensor")
        if any(n.name in ("moe_experts", "scaled_moe_experts", "gpt_oss_moe_experts") for n in nodes):
            raise ValueError("gpt_oss_moe_experts_layer: only one expert phase is allowed per static graph")

        NSLOT, KT2 = T * K, PAD // 128
        hq = self._scratch("gpt_oss_moe_experts.h_q", NSLOT * T * PAD)
        hsf = self._scratch("gpt_oss_moe_experts.h_q_scales", NSLOT * KT2 * SF_CHUNK, 0)
        partials = self._scratch("gpt_oss_moe_experts.partials", T * K * L * 4)
        w13_pieces, w2_pieces = E * w13_tiles * k_tiles, E * w2_tiles * k_tiles
        maps = [
            self._map("wblk", ("t", w13), (w13_pieces, 1)),
            self._map("wblk", ("t", w13), (w13_pieces, 2)),
            self._map("sf", ("t", w13_scales), (w13_pieces, 1)),
            self._map("sf", ("t", w13_scales), (w13_pieces, 2)),
            self._map("wblk", ("t", w2), (w2_pieces, 1)),
            self._map("wblk", ("t", w2), (w2_pieces, 2)),
            self._map("sf", ("t", w2_scales), (w2_pieces, 1)),
            self._map("sf", ("t", w2_scales), (w2_pieces, 2)),
        ]
        for kind, offset, map_dims in (
            ("act8", 0, (PAD, T)),
            ("act8kt", 0, (PAD, T, 2)),
            ("sf", T * PAD, (KT2, KT2)),
        ):
            first = self._map(kind, ("x", zq_node.info["buf"], offset, 0), map_dims)
            assert self._map(kind, ("x", zq_node.info["buf"], offset, 1), map_dims) == first + 1
            maps.append(first)
        maps.extend([
            # W2 streams one K tile at a time into a single T*128 activation
            # stage and one 512-byte scale stage; these map box extents must
            # therefore stay at one even though the backing buffers span KT2.
            self._map("act8kt", ("b", hq, 0), (PAD, NSLOT * T, 1)),
            self._map("sf", ("b", hsf, 0), (NSLOT * KT2, 1)),
        ])
        tensors = [z_q, routing, topk_w, x1, w13, w13_scales, w2, w2_scales, b13, b2, output]
        self._add_node(
            "gpt_oss_moe_experts", (self._num_sms(), 1, 1), block_dim,
            tensors, [(-1, -1, -1)] * len(tensors), [L, PAD], one_task_per_sm=True,
            counters=32 * 2 + NSLOT,
            buf_slots=[hq, hsf, partials, self._tensor_slot(routing), self._tensor_slot(topk_w),
                       self._tensor_slot(x1), self._tensor_slot(b13), self._tensor_slot(b2),
                       self._tensor_slot(output)],
            map_slots=maps,
        )

    def gpt_oss_moe_norm_layer(self, input: DTensor, moe_table: DTensor, weight: DTensor, output: DTensor,
                               sum_out: DTensor, eps: float, top_k: int, gemm2_width: int,
                               block_dim: tuple = (256, 1, 1)):
        """Blackwell GPT-OSS with FlashInfer's trtllm-gen MoE run unfinalized (do_finalize=False): its finalize, the
        residual add and the RMSNorm of each token (tasks/gpt_oss_moe_norm.cuh): task x = row x. sum_out = bf16(input +
        y), output = bf16(rmsnorm(sum_out) weight), with y finalizeKernel's bf16 output computed from moe_table (int64 [4]:
        the addresses of gemm2_output [rows, gemm2_width] bf16, expanded_idx_to_permuted_idx [R top_k] int32, the experts'
        weights [R, top_k] bf16, then R; rows past R add 0), which the host writes after each MoE call.
        params = [H, eps bits, top_k, gemm2_width]."""
        T, H = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("gpt_oss_moe_norm_layer", input=(input, bfloat16), moe_table=(moe_table, int64),
                     weight=(weight, bfloat16), output=(output, bfloat16), sum_out=(sum_out, bfloat16))
        assert moe_table.num_dims == 1 and moe_table.dim(0) == 4, "gpt_oss_moe_norm_layer: moe_table is int64 [4]"
        assert H % 8 == 0 and 1 <= top_k <= 8 and gemm2_width >= H and gemm2_width % 8 == 0
        self._gpt_oss_node("gpt_oss_moe_norm", (T, 1, 1), [input, moe_table, weight, output, sum_out],
                        [H, float_bits(eps), top_k, gemm2_width], block_dim)

    def gpt_oss_rope_append_layer(self, qkv: DTensor, qkv_bias: DTensor, cos: DTensor, sin: DTensor,
                                  qo_indptr: DTensor, kv_indptr: DTensor, kv_indices: DTensor, last_page_len: DTensor,
                                  k_cache: DTensor, v_cache: DTensor, seq_lens: DTensor, q_out: DTensor,
                                  num_q_heads: int, block_dim: tuple = (256, 1, 1)):
        """Blackwell GPT-OSS with the decode attention outside the layer kernel (FlashInfer's trtllm-gen, past 4K
        positions): gpt_oss_attention_split's work before its KV loop as a node (tasks/gpt_oss_rope_append.cuh),
        task x = request x: q_out [T, Q x D] bf16 = its token's q with the bias and RoPE, its K (RoPE) and V into the
        caches at its position, seq_lens [R] int32 = its positions with the token; the same roundings as the split
        task's. qkv: the QKV GEMM's fp32 K parts ("store"), qkv_bias [KVH x (Q / KVH + 2) x D] bf16.
        params = [Q, KVH, D, max seq, page, R]."""
        pages, page, KVH, D = (k_cache.dim(i) for i in range(4))
        R = qo_indptr.dim(0) - 1
        T = self._tokens(q_out.dim(0))
        assert qkv.dim(0) % T == 0 and qkv_bias.dim(0) == qkv.dim(1) == KVH * (num_q_heads // KVH + 2) * D
        assert q_out.dim(1) == num_q_heads * D and seq_lens.dim(0) == R and cos.dim(0) % page == 0
        self._dtypes("gpt_oss_rope_append_layer", qkv=(qkv, float32), qkv_bias=(qkv_bias, bfloat16),
                     k_cache=(k_cache, bfloat16), v_cache=(v_cache, bfloat16), seq_lens=(seq_lens, int32),
                     q_out=(q_out, bfloat16))
        self._gpt_oss_node("gpt_oss_rope_append", (R, 1, 1),
                        [qkv, qkv_bias, cos, sin, qo_indptr, kv_indptr, kv_indices, last_page_len, k_cache, v_cache,
                         seq_lens, q_out], [num_q_heads, KVH, D, cos.dim(0), page, R], block_dim)

    def gpt_oss_attention_split_layer(self, qkv: DTensor, k_cache: DTensor, v_cache: DTensor, cos: DTensor, sin: DTensor,
                                   qo_indptr: DTensor, kv_indptr: DTensor, kv_indices: DTensor, last_page_len: DTensor,
                                   parts: DTensor, num_q_heads: int, qkv_bias: DTensor = None, window: int = 0,
                                   output: DTensor = None, sinks: DTensor = None, full_direct: bool = False,
                                   block_dim: tuple = (256, 1, 1)):
        """gpt_oss_attention_layer's full attention for decode (a token a request), the KV split FlashDecoding-style as a
        pool (tasks/gpt_oss_attention_split.cuh): one task per SM; the SMs claim the step's units (request, split: a contiguous
        range of the request's positions, all KV heads, about GPT_OSS_ATTENTION_UNITS_PER_SM units an SM over the requests
        in proportion to their lengths) from a queue; each its normalized output and log2-sum-exp into parts, a flat fp32
        tensor gpt_oss_attention_parts_size long; gpt_oss_attention_merge_layer combines them (and the sinks). qkv_bias
        [KVH x (Q / KVH + 2) x D] bf16: qkv is the QKV GEMM's fp32 output, the tasks add the bias. The solver models it by
        its total work (search: a pool). window > 0: a sliding window, each request's positions from its length - window + 1
        (the tiles from there; kv_indices may be a ring: gpt_oss_next_token_layer's kv_indices_ring). params = [Q, KVH, D,
        max seq, page, units an SM, P (splits at most), has qkv bias, R(, window(, direct))]. output (with window > 0 and
        sinks): one split a request, which writes the final output [T, Q x D] bf16 itself (gpt_oss_attention_merge's formula
        for one split, with the sinks [Q] bf16): no merge node after it (a sliding window's few tiles). full_direct (with
        window 0, output and sinks; Blackwell GPT-OSS up to 4K positions): the same for full attention, a unit a request
        and head group (R x head groups units, the head's tiles over the group's warps), no merge."""
        pages, page, KVH, D = (k_cache.dim(i) for i in range(4))
        R, nsm = qo_indptr.dim(0) - 1, self._num_sms()
        # qkv [KP x T, ...]: the QKV GEMM's K parts (store_parts), which the tasks add (T: the graph's earlier layers')
        assert self.tokens is not None and qkv.dim(0) % self.tokens == 0 and (qkv.dim(0) == self.tokens or qkv_bias is not None)
        assert cos.dim(0) % page == 0 and page % 32 == 0 and parts.num_dims == 1
        assert parts.dim(0) == gpt_oss_attention_parts_size(R, num_q_heads, D, nsm)
        if qkv_bias is None:
            self._dtypes("gpt_oss_attention_split_layer", qkv=(qkv, bfloat16))
        else:
            assert qkv_bias.dim(0) == qkv.dim(1)
            self._dtypes("gpt_oss_attention_split_layer", qkv=(qkv, float32), qkv_bias=(qkv_bias, bfloat16))
        self._dtypes("gpt_oss_attention_split_layer", parts=(parts, float32))
        direct = output is not None
        assert not direct or ((window > 0 or full_direct) and sinks is not None and qkv_bias is not None), \
            "direct output: a sliding window (or full_direct), its sinks and the fp32 qkv"
        assert not full_direct or (direct and window == 0), "full_direct: window 0 and the output"
        if direct:
            self._dtypes("gpt_oss_attention_split_layer", output=(output, bfloat16), sinks=(sinks, bfloat16))
        tensors = [qkv, k_cache, v_cache, cos, sin, qo_indptr, kv_indptr, kv_indices, last_page_len, qkv_bias, None,
                   parts] + ([sinks, output] if direct else [])   # the output last: the node's output (graph.cc)
        present = [t for t in tensors if t is not None]
        # the cached tiles by TMA (the caches as [pages x page, KVH x D] bf16, a box 32 rows x one head); B200, the same
        # outputs bit for bit as the cp.async loads (GPTOSS_ATTN_TMA=0), 1-2% faster past 64K positions a request
        kv_maps = () if os.environ.get("GPTOSS_ATTN_TMA", "1") != "1" else tuple(
            self._map("kvrow", ("t", c), (pages * page, KVH * D * 2, 32)) for c in (k_cache, v_cache))
        self._add_node("gpt_oss_attention_split", (nsm, 1, 1), block_dim, present, [(-1, -1, -1)] * len(present),
                       [num_q_heads, KVH, D, cos.dim(0), page, gpt_oss_attention_units_per_sm(),
                        gpt_oss_attention_max_splits(nsm, R), int(qkv_bias is not None), R]
                       + ([window] if window or direct else []) + ([1] if direct else []),
                       one_task_per_sm=True, counters=64, map_slots=kv_maps,
                       buf_slots=[self._tensor_slot(t) if t is not None else -1 for t in tensors])

    def gpt_oss_attention_merge_layer(self, parts: DTensor, qo_indptr: DTensor, output: DTensor, num_q_heads: int,
                                   sinks: DTensor = None, block_dim: tuple = (256, 1, 1)):
        """The output of gpt_oss_attention_split_layer from its splits (tasks/gpt_oss_attention_merge.cuh), with the per-head
        sinks: task (x, y) = request x (its one token), query heads [HPT y, HPT y + HPT): HPT = 1 (a CTA a head: a
        request has many splits) when that grid fits the SMs, else 8. params = [Q, D, P (splits at most), has_sink, HPT, R
        (requests)]."""
        D, R, nsm = output.dim(1) // num_q_heads, qo_indptr.dim(0) - 1, self._num_sms()
        self._tokens(output.dim(0))
        hpt = 1 if R * num_q_heads <= nsm else 8
        self._gpt_oss_node("gpt_oss_attention_merge", (R, num_q_heads // hpt, 1), [parts, qo_indptr, sinks, output],
                        [num_q_heads, D, gpt_oss_attention_max_splits(nsm, R), int(sinks is not None), hpt, R], block_dim)

    def gpt_oss_gate_layer(self, o: DTensor, o_bias: DTensor, residual: DTensor, norm_weight: DTensor, router: DTensor,
                        router_bias: DTensor, num_tokens: DTensor, x1: DTensor, h: DTensor, weights: DTensor,
                        routing_indices: DTensor, eps: float, router_splits: int = None,
                        h_mxfp8: int = 0, logits_only: bool = False, z_q: bool = False,
                        block_dim: tuple = (256, 1, 1)):
        """What sits between o_proj and the routed experts, for one token a task (tasks/gpt_oss_gate.cuh): x1 = bf16(o +
        o_bias + residual), h = f16(RMSNorm(x1)), the router logits, the token's top-k (softmax, renormalized): its weights
        [T, TOPK] fp32 and routing column [E, T] i32. Outputs: x1, h, weights, routing_indices (graph.cc: gpt_oss_gate's
        four). Grid (T, S, 1): a token's router over S
        tasks, E / S experts each (S > 1: their logits through the routing column; the token's last task takes the top-k).
        S is a changeable grid dim (E / S a multiple of the task's warps, their router rows in one SM's shared memory): the
        plan picks it; router_splits is the default grid's (None: the smallest that fits). h_mxfp8 = HS: h as MXFP8 (FlashInfer's
        MXFP8-activation MoE input) in a uint8 h of T x HS x 33 / 32 bytes: bf16(h) as e4m3 in rows of HS (columns past H
        not written), then the UE8M0 scales [T][HS / 32]. o may be o_proj's K parts ("store", store_parts), which the task
        adds. logits_only: no top-k; routing_indices holds bf16(logit + bias) [T][E] at its start (an outside MoE's routing
        takes the top-k: FlashInfer's), weights untouched. z_q: h is the native experts' z_q (uint8 [T, ZQW], ZQW = 2944),
        gpt_oss_mxfp8_quant's output of f16(h) bit for bit, in this node's exchange buffer (that node left out;
        gpt_oss_moe_experts_layer takes it from here). params = [H, E, TOPK, eps bits[, HS (0: f16 h), logits only[, ZQW]]]."""
        T, H, E, TOPK = self._tokens(residual.dim(0)), o.dim(1), router.dim(0), weights.dim(1)
        assert o.dim(0) % T == 0, "gpt_oss_gate_layer: o [P x T, H] (o_proj's K parts, store_parts)"
        assert E % 32 == 0 and E <= 256, "gpt_oss_gate: experts a multiple of 32, at most 256 (32 a router warp)"
        warps = block_dim[0] // 32
        # a task's E / S router rows in shared memory (H x 2 B each): at most what one SM has, in whole warps' worth
        max_units = (227 * 1024 - 1024) // (2 * H) // warps
        fits = [s for s in range(1, E // warps + 1) if E % (s * warps) == 0 and E // (s * warps) <= max_units]
        S = router_splits or (fits[0] if fits else 0)
        if S not in fits:
            raise ValueError(f"gpt_oss_gate_layer: router_splits {S}: E ({E}) / S experts a multiple of the task's warps, "
                             f"their rows in one SM's shared memory (S in {fits})")
        self._dtypes("gpt_oss_gate_layer", o=(o, float32), residual=(residual, bfloat16), router=(router, bfloat16),
                     x1=(x1, bfloat16), h=(h, (float16, uint8)), weights=(weights, float32))
        HS = h_mxfp8
        assert HS == 0 or (HS >= H and HS % 32 == 0), "gpt_oss_gate_layer: padded h rows of at least H, a multiple of 32"
        ZQW = 2944 if z_q else 0
        if z_q:
            assert not (h_mxfp8 or logits_only) and H == 2880 and T in (8, 16, 32, 64), \
                "gpt_oss_gate_layer: z_q (GPT-OSS-120B, a token bucket) in place of MXFP8 h or the logits only"
            assert h.dtype == uint8 and (h.dim(0), h.dim(1)) == (T, ZQW), "gpt_oss_gate_layer: z_q h is uint8 [T, 2944]"
        elif h_mxfp8:
            assert h.dtype == uint8 and h.dim(0) * h.dim(1) == T * HS * 33 // 32, "h_mxfp8: uint8 h of T HS 33 / 32 bytes"
        else:
            assert h.dtype == float16 and h.dim(1) == H
        present = [o, o_bias, residual, norm_weight, router, router_bias, num_tokens, x1, h, weights, routing_indices]
        self._add_node("gpt_oss_gate", (T, S, 1), block_dim, present, [(-1, -1, -1)] * len(present),
                       [H, E, TOPK, float_bits(eps)] + ([HS, int(logits_only)] if HS or logits_only or ZQW else []) +
                       ([ZQW] if ZQW else []),
                       counters=1 + T,
                       **(dict(out_buffer=lambda n: (zq_bytes(T, ZQW), 0xFF, False), exchange=True, out_tensor=h)
                          if z_q else {}),
                       # S: E / S experts, whole warps' worth; the logits only: up to 8 tokens a task (grid x T / tokens)
                       changeable_grid_dims={1: (warps, 1, max_units, E), **({0: (1, 1, 8, T)} if logits_only else {})},
                       buf_slots=[self._tensor_slot(t) for t in present])

    def gpt_oss_next_token_layer(self, logits: DTensor, embed: DTensor, prompt: DTensor, x_next: DTensor, tokens: DTensor,
                              kv_indptr: DTensor, last_page_len: DTensor, kv_indices: DTensor, page_size: int,
                              num_tasks: int = None, kv_indices_ring: DTensor = None, ring_pages: int = 0,
                              block_dim: tuple = (256, 1, 1)):
        """Greedy decoding's step from the head to the next step's layers, R requests (tasks/gpt_oss_next_token.cuh): with p
        the position of request r's step that made its logits (row r; from the page table), its token at p + 1 is
        prompt[r][p + 1] while p + 1 < P, else the argmax of logits row r (torch's: the first maximum), stored to
        tokens[r][p + 1 - P]; a negative prompt token is the argmax too, stored over it (prompts of different lengths: -1
        past each one's length); its embedding row goes to x_next row r and the page table (kv_indptr [R + 1], last_page_len
        [R], kv_indices: request r's pages r MP .. in order, MP = kv_indices.dim(0) / R) advances to p + 1. prompt [R, P],
        tokens [R, G] i64. Outputs: x_next, tokens, kv_indptr, last_page_len, kv_indices (graph.cc: gpt_oss_next_token's
        five). num_tasks: about that many tasks share the argmax (the last one to finish the rest), each 256 PER logits a
        row; default one an SM (H100 GPT-OSS head, one request: its tail after lm_head 3.8 us at 132 tasks, 4.3 at 50).
        kv_indices_ring (kv_indices' shape) with ring_pages RP: a second page table, request r's page j at r RP + j % RP
        (sliding-window layers' caches of R RP pages; RP pages must cover the window and the step's page), a sixth output.
        params = [V, H, P, G, page, PER, R, MP, RP]."""
        V, H, R, P, G = logits.dim(1), embed.dim(1), prompt.dim(0), prompt.dim(1), tokens.dim(1)
        assert embed.dim(0) == V and x_next.dim(1) == H and tokens.dim(0) == R and R <= logits.dim(0) and \
            R <= x_next.dim(0) and kv_indptr.dim(0) == R + 1 and last_page_len.dim(0) == R and \
            kv_indices.dim(0) % R == 0, "gpt_oss_next_token_layer: R requests' prompts, tokens and page table"
        self._dtypes("gpt_oss_next_token_layer", logits=(logits, float32), embed=(embed, bfloat16),
                     x_next=(x_next, bfloat16))
        present = [logits, embed, prompt, x_next, tokens, kv_indptr, last_page_len, kv_indices]
        assert (kv_indices_ring is None) == (ring_pages == 0), "gpt_oss_next_token_layer: kv_indices_ring with ring_pages"
        if kv_indices_ring is not None:
            assert kv_indices_ring.dim(0) == kv_indices.dim(0)
            present.append(kv_indices_ring)
        per = -(-V // (block_dim[0] * (num_tasks or self._num_sms())))
        self._add_node("gpt_oss_next_token", (-(-V // (block_dim[0] * per)), 1, 1), block_dim, present,
                       [(-1, -1, -1)] * len(present), [V, H, P, G, page_size, per, R, kv_indices.dim(0) // R, ring_pages],
                       counters=2 + 2 * R, buf_slots=[self._tensor_slot(t) for t in present])

    # ---- the generated layer (static_schedule.py) ----
    def compile_static(self, schedule_paths, gpu_tensors=None, out_dir=None, extra_flags=None, profile=False, device=0,
                       rank=None, exchange=None, build_only=False):
        """Build the graph as it is now, one schedule.json per GPU (static_schedule.compile_static); profile: the timing build
        (per-task start / end stamps, static_harness.Harness.task_times); device: the CUDA device of GPU 0. rank / exchange:
        GPU `rank` alone in this process with the caller's exchange region (multicast address, local address[, every rank's
        address]), e.g. one TP rank of a serving framework (exchange_region_bytes)."""
        from .static_schedule import compile_static
        return compile_static(self, schedule_paths, gpu_tensors, out_dir, extra_flags=extra_flags, profile=profile,
                              device=device, rank=rank, exchange=exchange, build_only=build_only)

    def exchange_region_bytes(self) -> int:
        """The exchange region a rank-alone build needs from its caller (compile_static rank / exchange): both sets."""
        return 2 * self.exchange_layout()[0]
