"""Schedule files -> layer.cu -> built, loaded and given the tensors of every GPU.

A schedule file (schedule_gpu<g>.json, written by compiler.compile_plan) has:
  nodes                per graph node: name, grid, params, counter, buf, inputs (the node writing each input: its grid, counter,
                       buf, params; null: graph input)
  all_tasks            per task: node, pos (grid position), deps (the task ids it waits for)
  worker_task_queues   per SM, the task ids in the order the SM runs them
  info                 cluster_size (CTAs per cluster of the launch), gpu

layer.cu = five parts, each written by one function below:
  header_code     the kernel-wide sizes (tokens per step, GPUs, SMs: config.cuh), the exchange region's layout (from the layers:
                  StaticMegakernel.exchange_layout), StaticTask {node, x, y, z} (one entry of an SM's list), StaticNode /
                  StaticParams / StaticBufSlots / StaticMapSlots (a node's grid, counter, output buffer slot, params, own buffer
                  slots and map slots as template constants), the structs the host code receives; static_megakernel/core.cuh and
                  the used task types' files (tasks/<name>.cuh)
  smem_code       the launch's dynamic shared memory: the most any node's task type needs (its smem_<name>)
  task_tables     per GPU, the entries of every SM's list one after another, and where each SM's list begins
  kernel_code     layer_kernel: kernel_begin, a loop over this SM's entries with one `case` per node that calls the node's task
                  function static_mk::run_<name> with its node, params, buffer and map slots and its inputs' producers as template
                  arguments, kernel_end (core.cuh)
  host_code       HOST_CODE below: init (also the per-SM task tables on each GPU), one launch on every GPU, wait, the kernel's
                  instrumentation buffers by name (read by a test harness: static_harness.py), Python; the buffers and maps are
                  static_megakernel/host.cuh's, from the layers' slot args (host_slot_args)

  write_schedule(path, nodes, all_tasks, queues, info)      checks the lists cannot deadlock, writes the file
  generate_code(pk, schedules) -> str                       layer.cu
  compile_static(pk, schedule_paths, gpu_tensors, out_dir, extra_flags) -> StaticKernel
"""
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sysconfig
from typing import Dict, List, Optional


# ---------------- schedule file ----------------
def check_deadlock_free(all_tasks: List[dict], queues: List[List[int]], groups: List[List[int]] = ()) -> None:
    """Raise unless every task can run.
      1. every task is in exactly one SM's list
      2. put an edge a -> b for "b waits for a": b depends on a (deps), or a is right before b in an SM's list (the SM runs b
         only after a). The tasks of a concurrent group (they wait for each other while they run) count as one: they start only
         when every one of them can start. Remove, again and again, the tasks nothing waits on any more (a topological sort).
         If some tasks never get removed, they wait for each other in a circle: that plan would hang on the GPU."""
    num_tasks = len(all_tasks)
    rep_of = list(range(num_tasks))                  # a group's tasks -> its first task
    for group in groups:
        for t in group:
            rep_of[t] = group[0]
    seen = [0] * num_tasks
    for sm_list in queues:
        for t in sm_list:
            seen[t] += 1
    wrong = [t for t in range(num_tasks) if seen[t] != 1]
    if wrong:
        raise ValueError(f"tasks {wrong[:8]} are in {[seen[t] for t in wrong[:8]]} lists, must be in 1")

    edges = [(d, t) for t in range(num_tasks) for d in all_tasks[t]["deps"]]
    edges += [(sm_list[i - 1], sm_list[i]) for sm_list in queues for i in range(1, len(sm_list))]
    edges = {(rep_of[a], rep_of[b]) for a, b in edges if rep_of[a] != rep_of[b]}
    vertices = set(rep_of)
    successors: Dict[int, List[int]] = {}
    waiting_for = {v: 0 for v in vertices}
    for a, b in edges:
        successors.setdefault(a, []).append(b)
        waiting_for[b] += 1
    ready = [v for v in vertices if waiting_for[v] == 0]
    done = 0
    while ready:
        v = ready.pop()
        done += 1
        for s in successors.get(v, []):
            waiting_for[s] -= 1
            if waiting_for[s] == 0:
                ready.append(s)
    if done != len(vertices):
        stuck = [t for t in range(num_tasks) if waiting_for[rep_of[t]] > 0]
        raise ValueError(f"the task lists can deadlock: {len(stuck)} of {num_tasks} tasks wait for each other in a circle")


def check_twoshot_deadlock_free(gpus: List[tuple], kinds: Dict[int, str]) -> None:
    """Raise unless the GPUs' lists together can run with the cross-GPU waits of STATIC_AR_TWOSHOT (core.cuh).
    gpus: per GPU (all_tasks, queues, groups) as check_deadlock_free takes them. kinds: graph_idx -> "send" (allreduce_send)
    or "twoshot" (an hc_post, hc_post_mix, residual_add or sum_gpus reading an allreduce_send node's output).
    The waits, per GPU g, task t (the same task on GPU o: the task of the same node and grid position there):
      - t waits for its deps and for the task before it on its SM (as check_deadlock_free); a dep of an allreduce_send
        node: also for that send task on every GPU (the sums of every GPU land on g)
      - a two-shot task runs in two steps: step 1 (the owner's add + multicast) starts when t could start; t ends only
        after step 1 of the same task on every other GPU (step 2 polls the owners' sums; every GPU counts as an owner)
    Example (2 GPUs): GPU 0 SM 3 = [hc_post_mix 5, hc_post_mix 7], GPU 1 SM 3 = [hc_post_mix 7, hc_post_mix 5]:
    GPU 0's task 5 waits for GPU 1's task 5 (step 1), which is behind GPU 1's task 7, which waits for GPU 0's task 7,
    which is behind GPU 0's task 5: a circle (each GPU's lists alone pass check_deadlock_free). The same lists on every
    GPU always pass. The vertices: ("E", g, t) = task t on GPU g ended, ("S", g, t) = its step 1 done (two-shot tasks)."""
    succ: Dict[tuple, List[tuple]] = {}
    verts = set()
    reps, ids = [], []   # per GPU: task -> its group's first task; (node, pos) -> task id
    for all_tasks, queues, groups in gpus:
        rep = list(range(len(all_tasks)))
        for group in groups:
            for t in group:
                rep[t] = group[0]
        reps.append(rep)
        ids.append({(d["node"], tuple(d["pos"])): i for i, d in enumerate(all_tasks)})

    def edge(a, b):
        if a != b:
            succ.setdefault(a, []).append(b)
            verts.update((a, b))

    for g, (all_tasks, queues, groups) in enumerate(gpus):
        rep = reps[g]
        two = lambda t: kinds.get(all_tasks[t]["node"]) == "twoshot"
        end = lambda t: ("E", g, rep[t])
        entry = lambda t: ("S", g, t) if two(t) else end(t)
        for t, d in enumerate(all_tasks):
            verts.add(end(t))
            for p in d["deps"]:
                edge(end(p), entry(t))
                if kinds.get(all_tasks[p]["node"]) == "send":
                    key = (all_tasks[p]["node"], tuple(all_tasks[p]["pos"]))
                    for o in range(len(gpus)):
                        if o != g and key in ids[o]:
                            edge(("E", o, reps[o][ids[o][key]]), entry(t))
            if two(t):
                edge(("S", g, t), end(t))
                key = (d["node"], tuple(d["pos"]))
                for o in range(len(gpus)):
                    if o != g and key in ids[o]:
                        edge(("S", o, ids[o][key]), end(t))
        for sm_list in queues:
            for a, b in zip(sm_list, sm_list[1:]):
                edge(end(a), entry(b))
    waiting = {v: 0 for v in verts}
    for a, bs in succ.items():
        for b in bs:
            waiting[b] += 1
    ready = [v for v, n in waiting.items() if n == 0]
    done = 0
    while ready:
        v = ready.pop()
        done += 1
        for s in succ.get(v, []):
            waiting[s] -= 1
            if waiting[s] == 0:
                ready.append(s)
    if done != len(verts):
        stuck = sorted((v[1], gpus[v[1]][0][v[2]]["node"], tuple(gpus[v[1]][0][v[2]]["pos"])) for v, n in waiting.items()
                       if n > 0 and v[0] == "S")
        raise ValueError(f"STATIC_AR_TWOSHOT: the GPUs' task lists can deadlock across GPUs ({len(verts) - done} of "
                         f"{len(verts)} steps wait in a circle; two-shot tasks (gpu, node, pos) among them: {stuck[:6]}). "
                         f"A two-shot task waits for the same task on every other GPU: give the GPUs lists with the same "
                         f"order of these tasks (e.g. the same lists)")


def write_schedule(path: str, nodes: Dict[str, dict], all_tasks: List[dict], queues: List[List[int]], info: dict,
                   groups: List[List[int]] = ()) -> None:
    check_deadlock_free(all_tasks, queues, groups)
    doc = {"nodes": nodes, "all_tasks": all_tasks, "worker_task_queues": queues, "info": info}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)


def code_tag() -> str:
    """The version of the kernel templates a cost record measured: the md5 of include/mirage/static_megakernel/*.cuh and tasks/*.cuh (first 12
    hex digits). the cost records carry it ("code"); search.Costs(code=code_tag()) uses only the records of these templates,
    so times measured with other kernel code are not mixed in."""
    from ..kernel import get_key_paths
    _, include_path, _ = get_key_paths()
    h = hashlib.md5()
    root = os.path.join(include_path, "mirage", "static_megakernel")
    for path in sorted(glob.glob(os.path.join(root, "*.cuh")) + glob.glob(os.path.join(root, "tasks", "*.cuh"))):
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


# ---------------- code generation ----------------
THREADS = 256   # one CTA of 256 threads per SM (runtime.cuh: the warp roles)
MAX_TASKS_PER_SM = 64   # entries of an SM's task table (config.cuh): its list, then an end entry
STAGE_SLOT = 1 + THREADS // 32   # timing build, per list entry: start, each warp's end, then 2 stage stamps (KernelLocals::stage_stamps)
TIME_SLOTS = STAGE_SLOT + 2


def config_checks(used: List[str], tokens: int = 8, max_bufs: Optional[int] = None,
                  max_counter_lines: Optional[int] = None, stages: Optional[int] = None) -> List[str]:
    """static_asserts that the Python copies of the kernel's sizes (here and in static_megakernel.py) are config.cuh's and the
    used task types'."""
    from .static_megakernel import (HC_MIX_STRIDE, MAX_BUFS, MAX_MAPS, MAX_SUM_PARTS, MOE_PROF_WORDS, MOE_SPLIT_SLOTS,
                                    NODE_COUNTER_LINES, ring_stages, SF_CHUNK)
    checks = [f"static_mk::MAX_TASKS_PER_SM == {MAX_TASKS_PER_SM}", f"static_mk::MAX_BUFS == {max_bufs or MAX_BUFS}",
              f"static_mk::MAX_MAPS == {MAX_MAPS}", f"static_mk::NODE_COUNTER_LINES == {max_counter_lines or NODE_COUNTER_LINES}",
              f"static_mk::SMAX == {ring_stages(tokens, stages)}", f"static_mk::SF_CHUNK == {SF_CHUNK}"]
    if "sum_send" in used:
        checks.append(f"static_mk::MAX_SUM_PARTS == {MAX_SUM_PARTS}")
    if "hc_pre" in used:
        checks.append(f"static_mk::HC_MIX_STRIDE == {HC_MIX_STRIDE}")
    if "scaled_moe_experts" in used:
        checks += [f"static_mk::scaled_moe::MOE_SPLIT_SLOTS == {MOE_SPLIT_SLOTS}",
                   f"static_mk::scaled_moe::MOE_PROF_WORDS == {MOE_PROF_WORDS}"]
    return [f"static_assert({' && '.join(checks)}, \"the Python copies of the kernel's sizes (static_schedule.py, "
            'static_megakernel.py)");']


def ar_twoshot(node_names, tokens: int, num_gpus: int) -> bool:
    """The all-reduce of allreduce_send -> hc_post / hc_post_mix / residual_add / sum_gpus as a two-shot by token (core.cuh
    STATIC_AR_TWOSHOT, defined by header_code): a graph of T 64 on 4 GPUs (GLM-5.3-Flash's TP4 layers at bs 64) or on 8
    GPUs (GLM-5.3's TP8 layers at bs 64) with an allreduce_send and without sum_rmsnorm (it reads only the one-shot
    layout, e.g. Kimi K3's MoE)."""
    names = set(node_names)
    return tokens == 64 and num_gpus in (4, 8) and "allreduce_send" in names and "sum_rmsnorm" not in names


def reset_sms(schedule: dict) -> List[int]:
    """The SMs whose first task waits for another node's tasks (it has dependencies), or that have none: where a
    STATIC_NO_START_BARRIER kernel resets the next launch's buffer set, off the path (core.cuh kernel_begin)."""
    queues, tasks = schedule["worker_task_queues"], schedule["all_tasks"]
    return [sm for sm, q in enumerate(queues) if not q or tasks[q[0]]["deps"]]


def header_code(pk, nodes: Dict[str, dict], num_gpus: int, num_lists: int, profile: bool = False,
                schedules: List[dict] = ()) -> List[str]:
    set_bytes, hello, offsets, sizes = pk.exchange_layout()
    used = sorted({n["name"] for n in nodes.values()})
    rs = reset_sms(schedules[0]) if len(schedules) == 1 else []
    mask = [sum(1 << (sm - 64 * w) for sm in rs if sm // 64 == w) for w in range(4)]
    return [f"// layer.cu -- generated by mirage.mpk.static_schedule.compile_static from the graph and {num_gpus} "
            f"schedule.json files"] + (["#define STATIC_TIMING_BUILD 1   // timing hooks (e.g. GEMM stage stamps)"] if profile else []) + [
            "#include <cuda.h>", "#include <cuda_runtime.h>", "#include <initializer_list>", "#include <map>",
            "#include <string>", "#include <vector>", "",
            "// the kernel-wide sizes (config.cuh): tokens per step and GPUs (the graph's: StaticMegakernel.tokens, num_gpus), SMs (the",
            "// schedules' task lists per GPU)",
            f"#define STATIC_TOKENS {pk.tokens}", f"#define STATIC_GPUS {num_gpus}", f"#define STATIC_SMS {num_lists}", ""] + (
            ["#define STATIC_GEMM_STORE_PARTS 1   // \"store\" GEMMs: K parts at [part][T][N], rows past N not stored "
             "(gemm_tile.cuh tile_epilogue; StaticMegakernel.gemm_store_parts)", ""]
            if getattr(pk, "gemm_store_parts", False) else []) + (
            ["#define STATIC_AR_TWOSHOT 1   // the all-reduce as a two-shot by token (core.cuh; ar_twoshot)", ""]
            if ar_twoshot(used, pk.tokens, num_gpus) else []) + (
            [f"#define STATIC_MAX_BUFS {pk.max_bufs}   // buffer slots (config.cuh MAX_BUFS; StaticMegakernel.max_bufs)", ""]
            if getattr(pk, "max_bufs", None) else []) + (
            [f"#define STATIC_NODE_COUNTER_LINES {pk.max_counter_lines}   // counter lines (config.cuh NODE_COUNTER_LINES; "
             "StaticMegakernel.max_counter_lines)", ""]
            if getattr(pk, "max_counter_lines", None) else []) + (
            [f"#define STATIC_RING_STAGES {pk.ring_stages}   // the weight ring's stages (config.cuh SMAX; "
             "StaticMegakernel.ring_stages)", ""]
            if getattr(pk, "ring_stages", None) else []) + [
            "// the exchange region's layout (static_megakernel.py exchange_layout): one set's bytes, the start barrier's slots, per",
            "// buffer slot its offset and bytes (an exchange buffer; else 0)",
            f"#define STATIC_EXCHANGE_SET {set_bytes}", f"#define STATIC_EXCHANGE_HELLO {hello}",
            f"#define STATIC_EXCHANGE_OFFSETS {{{', '.join(map(str, offsets))}}}",
            f"#define STATIC_EXCHANGE_BYTES {{{', '.join(map(str, sizes))}}}", "",
            "// one GPU: the SMs whose first task waits for other tasks (or that have none), a bit each (reset_sms)",
            f"#define STATIC_RESET_SMS_N {len(rs)}",
            *[f"#define STATIC_RESET_SMS_MASK{w} {m}ull" for w, m in enumerate(mask)], "",
            *([f"#define STATIC_L2_PREFETCH {len(pk._prefetch)}   // the weights kernel_begin prefetches into L2 "
               "(StaticMegakernel.l2_prefetch_weights)", ""] if getattr(pk, "_prefetch", None) else []),
            # T = 64 with a GLM-5.3 indexer (a dsa_index_topk node of unit 1; GLM-5.3-Flash's is unit 4):
            # KernelLocals.idx_short (core.cuh) for dsa_common.cuh's ATTN64_IDXSKIP; other layers keep KernelLocals as
            # it was
            *(["#define STATIC_DSA_IDX_SHORT 1   // KernelLocals.idx_short (dsa_common.cuh idx_all_short)", ""]
              if pk.tokens == 64 and any(n["name"] == "dsa_index_topk" and n["params"][3] == 1 for n in nodes.values())
              else []),
            "struct StaticTask { int node, x, y, z; };   // one entry of an SM's list: the graph node and the task's grid position",
            "// a node: its grid, its first counter (-1: none) and its output buffer slot (-1: none); as an input's producer also its",
            "// params (v, then a 0)",
            "template <int X, int Y, int Z, int C = -1, int B = -1, int... P> struct StaticNode {",
            "  static constexpr int x = X, y = Y, z = Z, counter = C, buf = B;",
            "  static constexpr int v[sizeof...(P) + 1] = {P..., 0};",
            "};",
            "template <int... P> struct StaticParams { static constexpr int v[sizeof...(P) + 1] = {P..., 0}; };   // a node's params",
            "template <int... S> struct StaticBufSlots { static constexpr int v[sizeof...(S) + 1] = {S..., -1}; };   // a node's buffer slots (G::buf)",
            "template <int... S> struct StaticMapSlots { static constexpr int v[sizeof...(S) + 1] = {S..., -1}; };   // a node's map slots (Maps::m)",
            "",
            "// what the host code sees of one GPU / of all GPUs",
            "struct StaticGpuView {",
            "  int gpu;                                  // CUDA device index",
            "  std::map<std::string, void *> tensors;    // the graph's tensors on this GPU, by name",
            "};",
            "struct StaticContext { int num_gpus = 0, num_lists = 0; std::vector<StaticGpuView> gpus; };",
            '#include "mirage/static_megakernel/core.cuh"'] + \
        [f'#include "mirage/static_megakernel/tasks/{name}.cuh"' for name in used] + \
        config_checks(used, pk.tokens, getattr(pk, "max_bufs", None), getattr(pk, "max_counter_lines", None),
                      getattr(pk, "ring_stages", None)) + [""]


def task_tables(schedules: List[dict]) -> List[str]:
    """Per GPU g two C++ arrays:
      static_tasks_gpu<g>       the entries of SM 0's list, then SM 1's, ...: {node, x, y, z}
      static_list_begin_gpu<g>  SM k's entries are [begin[k], begin[k + 1])
    Example: SM 0 = [topk_route task 0, moe_experts task 0, allreduce_send task 0] -> {31, 0, 0, 0}, {36, 0, 0, 0}, {37, 0, 0, 0}; begin = {0, 3, ..}.
    static_init copies them into a per-SM table on each GPU (max_tasks entries per SM, the rest node = -1)."""
    lines = []
    for g, schedule in enumerate(schedules):
        entries, begin = [], [0]
        for sm_list in schedule["worker_task_queues"]:
            for t in sm_list:
                task = schedule["all_tasks"][t]
                entries.append("{%d, %d, %d, %d}" % (task["node"], *task["pos"]))
            begin.append(len(entries))
        lines.append(f"static const StaticTask static_tasks_gpu{g}[] = {{{', '.join(entries)}}};")
        lines.append(f"static const int static_list_begin_gpu{g}[] = {{{', '.join(map(str, begin))}}};")
    return lines


def task_args(node: dict) -> str:
    """A node's template arguments: the node (StaticNode: grid, counter, buffer slot), its params, its own buffer slots and map slots, and per input
    the node that writes it (with its params; StaticNode<0, 0, 0> for a graph input)."""
    def snode(grid, counter, buf, params=()):
        return "StaticNode<%s>" % ", ".join(str(v) for v in list(grid) + [counter, buf] + list(params))
    args = [snode(node["grid"], node["counter"], node["buf"]), "StaticParams<%s>" % ", ".join(str(p) for p in node["params"]),
            "StaticBufSlots<%s>" % ", ".join(str(v) for v in node["buf_slots"]),
            "StaticMapSlots<%s>" % ", ".join(str(v) for v in node["map_slots"])]
    args += [snode(i["grid"], i["counter"], i["buf"], i["params"]) if i else "StaticNode<0, 0, 0>" for i in node["inputs"]]
    return ", ".join(args)


def task_call(node: dict) -> str:
    """One node's call in the kernel loop: static_mk::run_<name> with its template arguments (task_args).
    static_mk::run_topk_route<StaticNode<8, 1, 1, -1, 2>, StaticParams<896, 16>, StaticBufSlots<1>, StaticMapSlots<>, StaticNode<7, 14, 1, -1, 0, 0, 7168, 896, 0>, StaticNode<0, 0, 0>>(maps, g, L, tk)"""
    return f"static_mk::run_{node['name']}<{task_args(node)}>(maps, g, L, tk)"


def smem_code(nodes: Dict[str, dict]) -> List[str]:
    """STATIC_SMEM_BYTES: the launch's dynamic shared memory, for the most any node's task type needs from the 1024-aligned base
    (static_mk::smem_<name> with the node's template arguments; config.cuh smem_launch_bytes adds the alignment)."""
    needs = [f"static_mk::smem_{node['name']}<{task_args(node)}>()" for _, node in sorted(nodes.items(), key=lambda kv: int(kv[0]))]
    return ["// the launch's dynamic shared memory: the most any node's task type needs (smem_<name>)",
            "constexpr int static_smem_need(std::initializer_list<int> v) { int m = 0; for (int x : v) m = x > m ? x : m; return m; }",
            "constexpr int STATIC_SMEM_BYTES = static_mk::smem_launch_bytes(static_smem_need({%s}));" % ", ".join(needs),
            'static_assert(STATIC_SMEM_BYTES <= 227 * 1024, "the dynamic shared memory of one SM");', ""]


def case_code(idx: str, node: dict) -> str:
    """One node's case in the kernel loop. A node whose task type has a dry pass (its layer's `dry`): the task function gets
    `warm` last: false for the node's first task on this SM (its code is not in the instruction cache yet: the task first runs
    its own code on stand-in inputs, no global stores, while its inputs are on their way; the same instructions as the real pass),
    true for the later ones (kernel_code keeps one flag per such node). The flag is a register of the kernel loop, so deciding
    costs almost nothing (checking whether the inputs have already landed would cost loads and a CTA barrier per task).
      case 29: static_mk::run_topk_route<...>(maps, g, L, tk, warm_29); warm_29 = true; break;"""
    run = task_call(node)
    if not node["dry"]:
        return f"      case {idx}: {run}; break;"
    return f"      case {idx}: {run[:-1]}, warm_{idx}); warm_{idx} = true; break;"


def kernel_code(nodes: Dict[str, dict], profile: bool = False) -> List[str]:
    """layer_kernel:
        __global__ void __launch_bounds__(256, 1) layer_kernel(const __grid_constant__ static_mk::Maps maps, static_mk::G g, StaticTask const *static_tasks) {
          static_mk::KernelLocals L; static_mk::kernel_begin(g, L);
          StaticTask const *my = static_tasks + blockIdx.x * (static_mk::MAX_TASKS_PER_SM);   // this SM's list
          for (int ti = 0; ti < static_mk::MAX_TASKS_PER_SM; ti++) {
            StaticTask const tk = my[ti];
            if (tk.node < 0) break;
            switch (tk.node) {
              case 26: static_mk::run_gemm_tile<StaticNode<7, 14, 1, -1, 0>, StaticParams<0, 7168, 896, 0>, ...>(maps, g, L, tk); break;
              ...                                                 // one case per node (task_call)
            }
          }
          static_mk::kernel_end(g, L);
        }
    profile: the timing build: one more kernel parameter, static_times, and per list entry ti thread 0 writes the task's start and
    lane 0 of every warp writes when its warp left the task (globaltimer ns; plain stores). Without profile the kernel is unchanged."""
    lines = ["", "// ---- the kernel ----"]
    if profile:
        lines += ["__device__ __forceinline__ unsigned long long static_now() { unsigned long long t; "
                  "asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }",
                  f"#define STATIC_TIME(ti) (static_times + ((size_t)blockIdx.x * (static_mk::MAX_TASKS_PER_SM) + (ti)) * {TIME_SLOTS})"]
    extra = ", unsigned long long *static_times" if profile else ""
    lines += [f"__global__ void __launch_bounds__({THREADS}, 1) layer_kernel(const __grid_constant__ static_mk::Maps maps, static_mk::G g, "
              f"StaticTask const *static_tasks{extra}) {{",
              "  static_mk::KernelLocals L; static_mk::kernel_begin(g, L);",
              "  StaticTask const *my = static_tasks + blockIdx.x * (static_mk::MAX_TASKS_PER_SM);"]
    lines += [f"  bool warm_{idx} = false;   // a task of node {idx} ran on this SM: its code is in the instruction cache"
              for idx, node in sorted(nodes.items(), key=lambda kv: int(kv[0])) if node["dry"]]
    lines += [
             "  for (int ti = 0; ti < static_mk::MAX_TASKS_PER_SM; ti++) {",
             "    StaticTask const tk = my[ti];",
             "    if (tk.node < 0) break;"]
    if profile:
        lines.append("    if (threadIdx.x == 0) STATIC_TIME(ti)[0] = static_now();")
        lines.append(f"    L.stage_stamps = STATIC_TIME(ti) + {STAGE_SLOT};   // e.g. GEMM tasks: [0] first load issued, [1] first stage landed")
    lines.append("    switch (tk.node) {")
    for idx, node in sorted(nodes.items(), key=lambda kv: int(kv[0])):
        lines.append(case_code(idx, node))
    lines.append("    }")
    if profile:
        lines.append("    if ((threadIdx.x & 31) == 0) STATIC_TIME(ti)[1 + threadIdx.x / 32] = static_now();   // this warp left the task")
    lines += ["  }", "  static_mk::kernel_end(g, L);", "}", ""]
    return lines


def launch_code(cs: int) -> str:
    """The kernel launch in static_launch. cs = the schedules' info "cluster_size" (compiler.compile_plan decides; 1: the plain
    launch; 2: pairs of CTAs 2k, 2k + 1 that share their shared memory (DSMEM), for sum_rmsnorm's on-chip swap; all 148 CTAs stay
    resident)."""
    if cs == 1:
        return "layer_kernel<<<static_mk::NSM, @THREADS@, (int)(@SMEM@), s.stream>>>(@LAUNCH_ARGS@, s.tasks STATIC_TIMES_ARG);"
    return "\n    ".join([
        "{",
        "  cudaLaunchConfig_t cfg = {};",
        "  cfg.gridDim = dim3(static_mk::NSM);",
        "  cfg.blockDim = dim3(@THREADS@);",
        "  cfg.dynamicSmemBytes = (size_t)(@SMEM@);",
        "  cfg.stream = s.stream;",
        "  cudaLaunchAttribute at[1];",
        "  at[0].id = cudaLaunchAttributeClusterDimension;",
        f"  at[0].val.clusterDim.x = {cs};",
        "  at[0].val.clusterDim.y = 1;",
        "  at[0].val.clusterDim.z = 1;",
        "  cfg.attrs = at;",
        "  cfg.numAttrs = 1;",
        "  ST_CK(cudaLaunchKernelEx(&cfg, layer_kernel, @LAUNCH_ARGS@, (StaticTask const *)s.tasks STATIC_TIMES_ARG));",
        "}"])


def cluster_size(schedules: List[dict]) -> int:
    """The CTAs per cluster the schedules were compiled for (compiler.compile_plan; the same on every GPU)."""
    sizes = {int(s["info"]["cluster_size"]) for s in schedules}
    if len(sizes) != 1:
        raise ValueError(f"the GPUs' schedules have different cluster sizes {sorted(sizes)}")
    return sizes.pop()


def host_code(pk, schedules: List[dict], profile: bool = False) -> List[str]:
    """HOST_CODE with every @NAME@ replaced: the slot args (StaticMegakernel.host_slot_args, e.g. {"buf.0": "out router_logits
    401408 255 1"}), the number of GPUs and of SMs (lists)."""
    args = pk.host_slot_args()
    args_code = ", ".join('{"%s", "%s"}' % (k, v) for k, v in args.items())
    num_gpus = len(schedules)
    fill = {
        "@LAUNCH@": launch_code(cluster_size(schedules)),     # first: its text has the other @NAME@s in it
        "@CLUSTER@": str(cluster_size(schedules)),
        "@INIT@": f"g_args = std::map<std::string, std::string>{{{args_code}}};\n  static_host_init(g_ctx, g_args);",
        "@ARGS@": f"std::map<std::string, std::string>{{{args_code}}}",
        "@LAUNCH_ARGS@": "static_host::g_gpus[gpu].maps, static_host::g_gpus[gpu].g",
        "@THREADS@": str(THREADS), "@SMEM@": "STATIC_SMEM_BYTES",
        "@TASKS@": ", ".join(f"static_tasks_gpu{g}" for g in range(num_gpus)),
        "@MAX_TASKS@": "static_mk::MAX_TASKS_PER_SM",
        "@BEGINS@": ", ".join(f"static_list_begin_gpu{g}" for g in range(num_gpus)),
        "@PROFILE@": "1" if profile else "0", "@SLOTS@": str(TIME_SLOTS), "@WARPS@": str(THREADS // 32),
    }
    code = HOST_CODE
    for placeholder, value in fill.items():
        code = code.replace(placeholder, value)
    return [code]


def generate_code(pk, schedules: List[dict], profile: bool = False) -> str:
    """layer.cu for pk's graph and one schedule per GPU. All GPUs run the same kernel, so their nodes (grids, params) and number
    of SM lists must be the same; only their task tables differ. profile: the timing build (kernel_code)."""
    nodes = schedules[0]["nodes"]
    if len(schedules) != pk.num_gpus:
        raise ValueError(f"{len(schedules)} schedules, the graph is divided over {pk.num_gpus} GPUs (StaticMegakernel.num_gpus)")
    for g, schedule in enumerate(schedules):
        if schedule["nodes"] != nodes:
            raise ValueError(f"schedule of GPU {g}: nodes differ from GPU 0's (one kernel for every GPU)")
        if len(schedule["worker_task_queues"]) != len(schedules[0]["worker_task_queues"]):
            raise ValueError("every GPU needs the same number of task lists")
    lines = header_code(pk, nodes, len(schedules), len(schedules[0]["worker_task_queues"]), profile, schedules)
    lines += smem_code(nodes)
    lines += task_tables(schedules)
    lines += kernel_code(nodes, profile)
    lines += host_code(pk, schedules, profile)
    return "\n".join(lines)


HOST_CODE = r"""
// ---- host: all GPUs of this process ----
#include <Python.h>
#include "mirage/static_megakernel/host.cuh"
#define ST_CK(x)                                                                                    \
  do {                                                                                              \
    cudaError_t e_ = (x);                                                                           \
    if (e_ != cudaSuccess) {                                                                        \
      fprintf(stderr, "layer: %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_));                  \
      exit(1);                                                                                      \
    }                                                                                               \
  } while (0)
static StaticTask const *const static_tasks_of[static_mk::GPUS] = {@TASKS@};
static int const *const static_list_begin[static_mk::GPUS] = {@BEGINS@};
struct StaticGpu {
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;                // recorded right before the kernel (static_elapsed)
  cudaEvent_t end = nullptr;                  // recorded after the kernel (static_wait, static_done, static_elapsed)
  StaticTask *tasks = nullptr;                // the per-SM task table on the GPU
  unsigned long long *times = nullptr;        // timing build: the per-task times
};
#define STATIC_PROFILE @PROFILE@
#if STATIC_PROFILE
#define STATIC_TIMES_ARG , s.times
#else
#define STATIC_TIMES_ARG
#endif
static size_t const static_times_count = (size_t)static_mk::NSM * (@MAX_TASKS@) * @SLOTS@;   // timing build: per SM, per list entry
static std::vector<StaticGpu> g_st;
static StaticContext g_ctx;
static std::map<std::string, std::string> g_args;
static unsigned long long g_launches = 0;
static int g_dev0 = 0;   // the CUDA device of GPU 0 (set_device_func; GPU g = device g_dev0 + g)

// local GPU g (device g_dev0 + g) running GPU `lists`' task lists: a stream, two events, the kernel's shared memory size, the
// per-SM task table on the GPU (max_tasks entries per SM: the SM's list, then node = -1); the view the host code gets (its
// tensors)
static void static_setup_gpu(int g, int lists, std::map<std::string, void *> const &tensors) {
  ST_CK(cudaSetDevice(g_dev0 + g));
  ST_CK(cudaStreamCreate(&g_st[g].stream));
  ST_CK(cudaEventCreate(&g_st[g].start));
  ST_CK(cudaEventCreate(&g_st[g].end));
  ST_CK(cudaFuncSetAttribute(layer_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(@SMEM@)));
  int const max_tasks = (int)(@MAX_TASKS@);
  std::vector<StaticTask> table((size_t)static_mk::NSM * max_tasks, StaticTask{-1, 0, 0, 0});
  for (int sm = 0; sm < static_mk::NSM; sm++) {
    int const b = static_list_begin[lists][sm], n = static_list_begin[lists][sm + 1] - b;
    if (n > max_tasks - 1) {
      fprintf(stderr, "layer: GPU %d SM %d: %d tasks, at most %d\n", lists, sm, n, max_tasks - 1);
      exit(1);
    }
    for (int i = 0; i < n; i++) table[(size_t)sm * max_tasks + i] = static_tasks_of[lists][b + i];
  }
  ST_CK(cudaMalloc(&g_st[g].tasks, table.size() * sizeof(StaticTask)));
  ST_CK(cudaMemcpy(g_st[g].tasks, table.data(), table.size() * sizeof(StaticTask), cudaMemcpyHostToDevice));
  StaticGpuView &v = g_ctx.gpus[g];
  v.gpu = g_dev0 + g;
  v.tensors = tensors;
}

// timing build: the times buffer is allocated after the layer's buffers, so those keep the addresses of the normal build (the
// buffers' addresses change the layer's time)
static void static_alloc_times() {
  if (STATIC_PROFILE)
    for (size_t g = 0; g < g_st.size(); g++) {
      ST_CK(cudaSetDevice(g_dev0 + (int)g));
      ST_CK(cudaMalloc(&g_st[g].times, static_times_count * sizeof(unsigned long long)));
    }
}

// every GPU of the layer in this process: per GPU static_setup_gpu; then static_host_init (peer access, the multicast exchange
// region)
static void static_init(std::vector<std::map<std::string, void *>> const &tensors) {
  int const n = static_mk::GPUS;
  if ((int)tensors.size() != n) {
    fprintf(stderr, "layer: built for %d GPUs, got tensors for %zu\n", n, tensors.size());
    exit(1);
  }
  g_st.assign(n, StaticGpu());
  g_ctx.num_gpus = n;
  g_ctx.num_lists = static_mk::NSM;
  g_ctx.gpus.assign(n, StaticGpuView());
  for (int g = 0; g < n; g++) static_setup_gpu(g, g, tensors[g]);
  @INIT@
  static_alloc_times();
}

// GPU `rank` of the layer in a process of its own (a serving framework's TP rank): this GPU only (device g_dev0), its rank's
// task lists, static_host_init_rank with the caller's exchange region (mc: its multicast address, rv: this GPU's copy,
// peers: every rank's copy mapped in this process, or none)
static void static_init_rank(int rank, std::map<std::string, void *> const &tensors, unsigned char *mc, unsigned char *rv,
                             std::vector<unsigned char *> const &peers) {
  if (rank < 0 || rank >= static_mk::GPUS) {
    fprintf(stderr, "layer: rank %d of %d GPUs\n", rank, static_mk::GPUS);
    exit(1);
  }
  g_st.assign(1, StaticGpu());
  g_ctx.num_gpus = 1;
  g_ctx.num_lists = static_mk::NSM;
  g_ctx.gpus.assign(1, StaticGpuView());
  static_setup_gpu(0, rank, tensors);
  static_host_init_rank(g_ctx, @ARGS@, rank, mc, rv, peers);
  static_alloc_times();
}

// one launch on every GPU: per GPU the resets on its stream; wait for every GPU (so all GPUs start together); then per
// GPU: event, kernel, event. Serving mode (STATIC_RESET_IN_KERNEL: the kernel resets its own buffers): no host step and no
// host wait; per GPU on its stream the flush of flush_bytes (> 0; L2 emptied) and the GPUs' line-up (host.cuh
// static_host_prelude), then event, kernel, event (the events time the launch as a server sees it: static_elapsed)
static void static_launch(size_t flush_bytes) {
  int const n = (int)g_st.size();
  for (int g = 0; g < n; g++) {
    StaticGpu &s = g_st[g];
    ST_CK(cudaSetDevice(g_dev0 + g));
    static_host_reset(g, s.stream, g_launches);
    if (STATIC_PROFILE) ST_CK(cudaMemsetAsync(s.times, 0, static_times_count * sizeof(unsigned long long), s.stream));
  }
#ifndef STATIC_RESET_IN_KERNEL
  (void)flush_bytes;
  for (int g = 0; g < n; g++) {
    ST_CK(cudaSetDevice(g_dev0 + g));
    ST_CK(cudaStreamSynchronize(g_st[g].stream));
  }
#endif
  for (int gpu = 0; gpu < n; gpu++) {
    StaticGpu &s = g_st[gpu];
    ST_CK(cudaSetDevice(g_dev0 + gpu));
#ifdef STATIC_RESET_IN_KERNEL
    static_host_prelude(gpu, s.stream, flush_bytes, (unsigned)(g_launches + 1));
#endif
    ST_CK(cudaEventRecord(s.start, s.stream));
    @LAUNCH@
    ST_CK(cudaGetLastError());
    ST_CK(cudaEventRecord(s.end, s.stream));
  }
  g_launches++;
}

// one launch on the caller's stream, for a layer inside another framework's step (one GPU, the serving build
// -DSTATIC_RESET_IN_KERNEL: the kernel resets its own buffers): no host resets, no sync, no event, so a CUDA graph can capture
// it between the framework's kernels. pdl: a programmatic launch (PDL): the kernel's start (its resets, the barrier over the
// SMs) overlaps the previous kernel; it waits for that kernel before reading its output (core.cuh kernel_begin).
static const char *static_launch_stream(cudaStream_t stream, bool pdl) {
#ifndef STATIC_RESET_IN_KERNEL
  return "launch_stream needs the serving build (-DSTATIC_RESET_IN_KERNEL)";
#else
  if (g_st.size() != 1) return "launch_stream: one GPU in this process (a layer built for one GPU, or init_rank_func)";
  int const gpu = 0;
  StaticGpu &s = g_st[0];
  ST_CK(cudaSetDevice(g_dev0));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_mk::NSM);
  cfg.blockDim = dim3(@THREADS@);
  cfg.dynamicSmemBytes = (size_t)(@SMEM@);
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (@CLUSTER@ > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = @CLUSTER@;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  ST_CK(cudaLaunchKernelEx(&cfg, layer_kernel, @LAUNCH_ARGS@, (StaticTask const *)s.tasks STATIC_TIMES_ARG));
  g_launches++;
  return nullptr;
#endif
}

// per GPU the time between the last launch's two events, in microseconds (after static_wait)
static cudaError_t static_elapsed(std::vector<float> &us) {
  us.assign(g_st.size(), 0.f);
  for (size_t g = 0; g < g_st.size(); g++) {
    ST_CK(cudaSetDevice(g_dev0 + (int)g));
    float ms = 0.f;
    cudaError_t const e = cudaEventElapsedTime(&ms, g_st[g].start, g_st[g].end);
    if (e != cudaSuccess) return e;
    us[g] = ms * 1000.f;
  }
  return cudaSuccess;
}

// wait for every GPU's end event
static cudaError_t static_wait() {
  for (size_t g = 0; g < g_st.size(); g++) {
    ST_CK(cudaSetDevice(g_dev0 + (int)g));
    cudaError_t const e = cudaEventSynchronize(g_st[g].end);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

// whether every GPU's end event has passed (no wait)
static cudaError_t static_done(bool *done) {
  *done = true;
  for (size_t g = 0; g < g_st.size(); g++) {
    ST_CK(cudaSetDevice(g_dev0 + (int)g));
    cudaError_t const e = cudaEventQuery(g_st[g].end);
    if (e == cudaErrorNotReady) {
      *done = false;
    } else if (e != cudaSuccess) {
      return e;
    }
  }
  return cudaSuccess;
}

// GPU g's instrumentation buffer `name` (the kernel's: host.cuh static_host_buffer; the timing build's "task_times"), copied
// on a non-blocking stream (readable while a launch has not finished)
static cudaError_t static_read(int g, std::string const &name, std::vector<char> &out) {
  void const *p = nullptr;
  size_t bytes = 0;
  if (name == "task_times" && STATIC_PROFILE) {
    p = g_st[g].times;
    bytes = static_times_count * sizeof(unsigned long long);
  } else {
    static_host_buffer(g, name, p, bytes);
  }
  if (!p) return cudaErrorInvalidValue;
  out.resize(bytes);
  ST_CK(cudaSetDevice(g_dev0 + g));
  cudaStream_t nb;
  cudaError_t e = cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking);
  if (e != cudaSuccess) return e;
  e = cudaMemcpyAsync(out.data(), p, bytes, cudaMemcpyDeviceToHost, nb);
  if (e == cudaSuccess) e = cudaStreamSynchronize(nb);
  cudaStreamDestroy(nb);
  return e;
}

// ---- instances (one GPU, serving mode): the same kernel and schedule over more sets of tensors (a model's layers: each
// its own weights, buffers, counters and launch number), launched in order on a stream the caller gives, each a programmatic
// dependent launch of the kernel before it (PDL: its CTAs start, and reset their own buffers, as the previous kernel's CTAs
// leave their SMs; kernel_begin's griddepcontrol.wait holds them before they read its output) ----
static std::vector<static_host::GpuState> g_inst;

static void static_add_instance(std::map<std::string, void *> const &tensors) {
#ifndef STATIC_RESET_IN_KERNEL
  (void)tensors;
  fprintf(stderr, "layer: instances need the serving build (-DSTATIC_RESET_IN_KERNEL)\n");
  exit(1);
#else
  using namespace static_host;
  if (static_mk::GPUS != 1 || g_st.empty()) {
    fprintf(stderr, "layer: instances are for a one-GPU layer, after init\n");
    exit(1);
  }
  ST_CK(cudaSetDevice(g_dev0));
  g_inst.emplace_back();
  GpuState &s = g_inst.back();
  s.g = G{};
  s.g.rank = 0;
  s.g.rv = dmalloc<unsigned char>(s, 2 * EXCHANGE_SET);
  ST_CK(cudaMemset(s.g.rv, 0, 2 * EXCHANGE_SET));
  s.args = g_args;
  s.tensors = tensors;
  build_bufs(s, tensors, g_args);
  build_shell_buffers(s);
  build_maps(s.maps, s, tensors, g_args);
  build_serving(s);
#endif
}

// instances [first, first + count) on stream st, each programmatically dependent on the work before it on st (the
// first one only if pdl_first: StaticKernel.launch_instances turns it off when the stream's last launch was this instance)
static void static_launch_instances(int first, int count, cudaStream_t st, bool pdl_first) {
  if (first < 0 || first + count > (int)g_inst.size()) {
    fprintf(stderr, "layer: instances %d..%d, %zu added\n", first, first + count - 1, g_inst.size());
    exit(1);
  }
  ST_CK(cudaSetDevice(g_dev0));
  for (int i = first; i < first + count; i++) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_mk::NSM);
    cfg.blockDim = dim3(@THREADS@);
    cfg.dynamicSmemBytes = (size_t)(@SMEM@);
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = (i > first || pdl_first) ? 1 : 0;
#if STATIC_PROFILE
    ST_CK(cudaLaunchKernelEx(&cfg, layer_kernel, g_inst[i].maps, g_inst[i].g, (StaticTask const *)g_st[0].tasks, g_st[0].times));
#else
    ST_CK(cudaLaunchKernelEx(&cfg, layer_kernel, g_inst[i].maps, g_inst[i].g, (StaticTask const *)g_st[0].tasks));
#endif
  }
}

static void static_finalize() {
  for (static_host::GpuState &s : g_inst) {
    cudaSetDevice(g_dev0);
    for (void *p : s.owned) cudaFree(p);
  }
  g_inst.clear();
  static_host_finalize(g_ctx);
  for (size_t g = 0; g < g_st.size(); g++) {
    StaticGpu &s = g_st[g];
    cudaSetDevice(g_dev0 + (int)g);
    if (s.tasks) cudaFree(s.tasks);
    if (s.times) cudaFree(s.times);
    cudaEventDestroy(s.start);
    cudaEventDestroy(s.end);
    cudaStreamDestroy(s.stream);
  }
  g_st.clear();
}

// ---- Python binding: module __mirage_static_launcher ----
static PyObject *py_init(PyObject *self, PyObject *args) {
  PyObject *py_names, *py_ptrs;
  if (!PyArg_ParseTuple(args, "OO", &py_names, &py_ptrs)) return NULL;
  if (!PyList_Check(py_names) || !PyList_Check(py_ptrs) || PyList_Size(py_names) != PyList_Size(py_ptrs)) {
    PyErr_SetString(PyExc_TypeError, "names / pointers: one list per GPU");
    return NULL;
  }
  std::vector<std::map<std::string, void *>> tensors(PyList_Size(py_names));
  for (Py_ssize_t g = 0; g < PyList_Size(py_names); g++) {
    PyObject *nl = PyList_GetItem(py_names, g), *pl = PyList_GetItem(py_ptrs, g);
    if (!PyList_Check(nl) || !PyList_Check(pl) || PyList_Size(nl) != PyList_Size(pl)) {
      PyErr_SetString(PyExc_TypeError, "bad tensor lists");
      return NULL;
    }
    for (Py_ssize_t i = 0; i < PyList_Size(nl); i++) {
      const char *s = PyUnicode_AsUTF8(PyList_GetItem(nl, i));
      if (!s) return NULL;
      tensors[g][s] = PyLong_AsVoidPtr(PyList_GetItem(pl, i));
    }
  }
  if (PyErr_Occurred()) return NULL;
  static_init(tensors);
  Py_RETURN_NONE;
}
static PyObject *py_init_rank(PyObject *self, PyObject *args) {
  int rank;
  PyObject *nl, *pl;
  unsigned long long mc, rv;
  PyObject *pv = NULL;
  if (!PyArg_ParseTuple(args, "iOOKK|O", &rank, &nl, &pl, &mc, &rv, &pv)) return NULL;
  std::vector<unsigned char *> peers;
  if (pv != NULL && pv != Py_None) {
    if (!PyList_Check(pv)) {
      PyErr_SetString(PyExc_TypeError, "peers: a list of every rank's exchange region address");
      return NULL;
    }
    for (Py_ssize_t i = 0; i < PyList_Size(pv); i++)
      peers.push_back(reinterpret_cast<unsigned char *>(PyLong_AsUnsignedLongLong(PyList_GetItem(pv, i))));
  }
  if (!PyList_Check(nl) || !PyList_Check(pl) || PyList_Size(nl) != PyList_Size(pl)) {
    PyErr_SetString(PyExc_TypeError, "names / pointers: this GPU's lists");
    return NULL;
  }
  std::map<std::string, void *> tensors;
  for (Py_ssize_t i = 0; i < PyList_Size(nl); i++) {
    const char *s = PyUnicode_AsUTF8(PyList_GetItem(nl, i));
    if (!s) return NULL;
    tensors[s] = PyLong_AsVoidPtr(PyList_GetItem(pl, i));
  }
  if (PyErr_Occurred()) return NULL;
  static_init_rank(rank, tensors, reinterpret_cast<unsigned char *>(mc), reinterpret_cast<unsigned char *>(rv), peers);
  Py_RETURN_NONE;
}
static PyObject *py_launch(PyObject *self, PyObject *args) {
  unsigned long long flush_bytes = 0;
  if (!PyArg_ParseTuple(args, "|K", &flush_bytes)) return NULL;
  static_launch((size_t)flush_bytes);
  Py_RETURN_NONE;
}
static PyObject *py_elapsed(PyObject *self, PyObject *args) {
  std::vector<float> us;
  cudaError_t const err = static_elapsed(us);
  if (err != cudaSuccess) { PyErr_Format(PyExc_RuntimeError, "event times not readable: %s", cudaGetErrorString(err)); return NULL; }
  PyObject *out = PyList_New((Py_ssize_t)us.size());
  for (size_t g = 0; g < us.size(); g++) PyList_SetItem(out, (Py_ssize_t)g, PyFloat_FromDouble(us[g]));
  return out;
}
static PyObject *py_set_device(PyObject *self, PyObject *args) {
  int d;
  if (!PyArg_ParseTuple(args, "i", &d)) return NULL;
  if (!g_st.empty()) { PyErr_SetString(PyExc_RuntimeError, "set_device before init"); return NULL; }
  g_dev0 = d;
  Py_RETURN_NONE;
}
static PyObject *py_rebind(PyObject *self, PyObject *args) {
  const char *name;
  unsigned long long ptr;
  if (!PyArg_ParseTuple(args, "sK", &name, &ptr)) return NULL;
  if (g_st.size() != 1) { PyErr_SetString(PyExc_RuntimeError, "rebind: a layer built for one GPU"); return NULL; }
  ST_CK(cudaSetDevice(g_dev0));
  if (!static_host_rebind(0, name, reinterpret_cast<void *>(ptr))) {
    PyErr_Format(PyExc_KeyError, "rebind: no buffer slot or tensor map reads graph tensor %s", name);
    return NULL;
  }
  Py_RETURN_NONE;
}
static PyObject *py_launch_stream(PyObject *self, PyObject *args) {
  unsigned long long stream;
  int pdl;
  if (!PyArg_ParseTuple(args, "Kp", &stream, &pdl)) return NULL;
  const char *err = static_launch_stream(reinterpret_cast<cudaStream_t>(stream), pdl != 0);
  if (err) { PyErr_SetString(PyExc_RuntimeError, err); return NULL; }
  Py_RETURN_NONE;
}
static PyObject *py_wait(PyObject *self, PyObject *args) {
  cudaError_t err;
  Py_BEGIN_ALLOW_THREADS
  err = static_wait();
  Py_END_ALLOW_THREADS
  if (err != cudaSuccess) { PyErr_Format(PyExc_RuntimeError, "layer kernel failed: %s", cudaGetErrorString(err)); return NULL; }
  Py_RETURN_NONE;
}
static PyObject *py_done(PyObject *self, PyObject *args) {
  bool done = false;
  cudaError_t const err = static_done(&done);
  if (err != cudaSuccess) { PyErr_Format(PyExc_RuntimeError, "layer kernel failed: %s", cudaGetErrorString(err)); return NULL; }
  return PyBool_FromLong(done);
}
static PyObject *py_read(PyObject *self, PyObject *args) {
  int g;
  const char *name;
  if (!PyArg_ParseTuple(args, "is", &g, &name)) return NULL;
  if (g < 0 || g >= (int)g_st.size()) { PyErr_Format(PyExc_IndexError, "GPU %d: the layer runs on %zu", g, g_st.size()); return NULL; }
  std::vector<char> h;
  cudaError_t const err = static_read(g, name, h);
  if (err == cudaErrorInvalidValue) { PyErr_Format(PyExc_KeyError, "no instrumentation buffer %s", name); return NULL; }
  if (err != cudaSuccess) { PyErr_Format(PyExc_RuntimeError, "%s of GPU %d not readable: %s", name, g, cudaGetErrorString(err)); return NULL; }
  return PyBytes_FromStringAndSize(h.data(), (Py_ssize_t)h.size());
}
// the sizes a test harness needs to read the instrumentation buffers (config.cuh, and the timing build's per-entry slots)
static PyObject *py_layout(PyObject *self, PyObject *args) {
  using namespace static_mk;
#ifdef STATIC_RESET_IN_KERNEL
  PyObject *const serving = Py_True;
#else
  PyObject *const serving = Py_False;
#endif
  return Py_BuildValue("{s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:O,s:i,s:i,s:i,s:O}",
                       "num_gpus", static_mk::GPUS, "num_sms", static_mk::NSM,
                       "counter_lines", NODE_COUNTER_LINES, "counters_per_line", NCNT / NODE_COUNTER_LINES,
                       "num_stamps", NSTAMP, "stamp_start", STAMP_START, "stamp_task0", STAMP_TASK0, "stamp_task1", STAMP_TASK1,
                       "stamp_end", STAMP_END, "profile", STATIC_PROFILE ? Py_True : Py_False,
                       "max_tasks", (int)(@MAX_TASKS@), "time_slots", @SLOTS@, "warps", @WARPS@, "serving", serving);
}
static PyObject *py_finalize(PyObject *self, PyObject *args) { static_finalize(); Py_RETURN_NONE; }
static PyObject *py_add_instance(PyObject *self, PyObject *args) {
  PyObject *nl, *pl;
  if (!PyArg_ParseTuple(args, "OO", &nl, &pl)) return NULL;
  if (!PyList_Check(nl) || !PyList_Check(pl) || PyList_Size(nl) != PyList_Size(pl)) {
    PyErr_SetString(PyExc_TypeError, "names / pointers: two lists of one length");
    return NULL;
  }
  std::map<std::string, void *> tensors;
  for (Py_ssize_t i = 0; i < PyList_Size(nl); i++)
    tensors[PyUnicode_AsUTF8(PyList_GetItem(nl, i))] = PyLong_AsVoidPtr(PyList_GetItem(pl, i));
  static_add_instance(tensors);
  return PyLong_FromSize_t(g_inst.size() - 1);
}
static PyObject *py_launch_instances(PyObject *self, PyObject *args) {
  int first, count, pdl_first = 1;
  unsigned long long stream;
  if (!PyArg_ParseTuple(args, "iiK|i", &first, &count, &stream, &pdl_first)) return NULL;
  static_launch_instances(first, count, (cudaStream_t)stream, pdl_first != 0);
  Py_RETURN_NONE;
}
static PyMethodDef StaticMethods[] = {
  {"init_func", py_init, METH_VARARGS, "the graph's tensors of every GPU (names, pointers): the buffers and maps"},
  {"init_rank_func", py_init_rank, METH_VARARGS,
   "(rank, names, pointers, multicast address, local address[, every rank's address]): one GPU of the layer in a process of its own, the exchange region the caller's"},
  {"launch_func", py_launch, METH_VARARGS, "one launch on every GPU ([flush bytes]: serving mode, L2 emptied on the stream first)"},
  {"elapsed_func", py_elapsed, METH_NOARGS, "per GPU the microseconds between the events around the last launch's kernel"},
  {"set_device_func", py_set_device, METH_VARARGS, "(device): the CUDA device of GPU 0, before init_func"},
  {"launch_stream_func", py_launch_stream, METH_VARARGS, "(stream, pdl): one launch on the caller's stream (one GPU, serving build)"},
  {"rebind_func", py_rebind, METH_VARARGS, "(name, pointer): graph tensor name read at that address from the next launch on (one GPU)"},
  {"wait_func", py_wait, METH_NOARGS, "wait for every GPU"},
  {"done_func", py_done, METH_NOARGS, "whether every GPU has finished the last launch (no wait)"},
  {"read_func", py_read, METH_VARARGS, "(gpu, name): an instrumentation buffer's bytes (also while a launch has not finished)"},
  {"layout_func", py_layout, METH_NOARGS, "the sizes of the instrumentation buffers"},
  {"finalize_func", py_finalize, METH_NOARGS, "free everything"},
  {"add_instance_func", py_add_instance, METH_VARARGS, "(names, pointers): one more set of tensors (one GPU, serving); its index"},
  {"launch_instances_func", py_launch_instances, METH_VARARGS, "(first, count, stream[, pdl_first]): those instances in order on the stream, PDL"},
  {NULL, NULL, 0, NULL}};
static struct PyModuleDef StaticModuleDef = {PyModuleDef_HEAD_INIT, "__mirage_static_launcher", NULL, -1, StaticMethods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit___mirage_static_launcher(void) { return PyModule_Create(&StaticModuleDef); }
"""


_LAST_LAUNCH = {}   # stream -> (kernel, instance; -1: launch_stream) of the last launch there through StaticKernel


class StaticKernel:
    """The built layer, driving len(schedule_paths) GPUs from this process: launch, wait, and the kernel's instrumentation buffers
    for a test harness (static_harness.Harness: L2 emptied, timeout, spans, task times)."""

    def __init__(self, module, num_gpus: int, cu_path: str, so_path: str):
        self.module = module
        self.num_gpus = num_gpus
        self.cu_path = cu_path
        self.so_path = so_path
        self._finalized = False

    def launch(self, flush_bytes: int = 0):
        """One launch on every GPU: per GPU the resets, then (every GPU's resets done) the kernel. Serving mode (layout()
        "serving": built with -DSTATIC_RESET_IN_KERNEL): the kernel resets its own buffers, no host step or wait; flush_bytes > 0:
        L2 emptied on each GPU's stream first, then the GPUs lined up (more than one), then the kernel."""
        self.module.launch_func(int(flush_bytes))

    def elapsed_us(self) -> List[float]:
        """Per GPU the microseconds between the events right before and after the last launch's kernel (after wait). In serving
        mode with flush_bytes > 0 the launch is queued while the flush runs, so this is the kernel as a server sees it."""
        return self.module.elapsed_func()

    def rebind(self, name: str, ptr: int):
        """Graph tensor `name` (read by pointer or through a tensor map) at device address ptr from the next launch on (one GPU):
        a layer inside another framework's step reads the framework's own buffers, no copy. A CUDA graph captures the address
        bound at its capture."""
        self.module.rebind_func(name, int(ptr))

    def launch_stream(self, stream: int, pdl: bool = True):
        """One launch on the caller's CUDA stream (torch.cuda.current_stream().cuda_stream), capturable in a CUDA graph: a layer
        built for one GPU with -DSTATIC_RESET_IN_KERNEL, inside another framework's step; pdl: a programmatic launch.
        With pdl, the launch must not directly follow a launch of the same kernel and tensors (the same buffers) on the
        stream: its start resets those buffers while that launch's other SMs may still use them (core.cuh kernel_begin),
        which can stall it, so such a launch is made a plain one (tracked with launch_instances' launches; the graph's
        own tensors are instance -1)."""
        key = int(stream)
        pdl = bool(pdl) and _LAST_LAUNCH.get(key) != (id(self), -1)
        self.module.launch_stream_func(key, pdl)
        _LAST_LAUNCH[key] = (id(self), -1)

    def wait(self):
        """Wait for every GPU; RuntimeError if a kernel failed."""
        self.module.wait_func()

    def done(self) -> bool:
        """Whether every GPU has finished the last launch (no wait); RuntimeError if a kernel failed."""
        return self.module.done_func()

    def read(self, gpu: int, name: str) -> bytes:
        """GPU gpu's instrumentation buffer `name` (layout() gives the sizes), also while a launch has not finished:
        "counters"       uint32 [counter_lines][counters_per_line], the nodes' task counters
        "stamps"         int64 [num_sms][num_stamps], globaltimer ns per SM (stamp_start, stamp_task0, stamp_task1, stamp_end)
        "start_barrier"  int64 [1], globaltimer ns of the last SM past the start barrier
        "task_times"     timing build: uint64 [num_sms][max_tasks][time_slots] per list entry: start, each warp's end, 2 stage
                         stamps"""
        return self.module.read_func(int(gpu), name)

    def layout(self) -> dict:
        """The sizes of the instrumentation buffers (read)."""
        return self.module.layout_func()

    def add_instance(self, tensors: dict) -> int:
        """One more set of the graph's tensors ({name: torch tensor}; one GPU, the serving build): its own buffers, maps and
        counters, run by launch_instances. Returns its index."""
        return self.module.add_instance_func(list(tensors.keys()), [t.data_ptr() for t in tensors.values()])

    def launch_instances(self, first: int, count: int, stream=None):
        """Instances [first, first + count) in order on `stream` (a torch.cuda.Stream; default: the current one), each a
        programmatic dependent launch (PDL) of the work before it there, except an instance that directly follows its own
        last launch on the stream: a PDL launch's start resets its buffers while the previous launch's other SMs may still
        use them (core.cuh kernel_begin), so that one waits for it (a plain launch). Different instances (their own
        buffers) keep PDL; only launches through launch_instances are tracked (other work between two launches of the
        same instance: the second is still a plain launch, the safe side)."""
        import torch
        stream = stream or torch.cuda.current_stream()
        key = int(stream.cuda_stream)
        pdl_first = _LAST_LAUNCH.get(key) != (id(self), int(first))
        self.module.launch_instances_func(int(first), int(count), key, int(pdl_first))
        _LAST_LAUNCH[key] = (id(self), int(first + count - 1))

    def finalize(self):
        if not self._finalized:
            self.module.finalize_func()
            self._finalized = True


def compile_command(cu_path: str, so_path: str, extra_flags: Optional[List[str]] = None,
                    target_cc: Optional[int] = None) -> List[str]:
    """-O3 -std=c++17, the arch (target_cc; None: the GPU's own), -lcuda, plus
    what a Python extension needs (-shared, -fPIC, the Python headers)."""
    import torch
    from ..kernel import get_key_paths
    _, include_path, _ = get_key_paths()
    major, minor = divmod(target_cc, 10) if target_cc else torch.cuda.get_device_capability(0)
    arch = f"{major}{minor}a" if major >= 9 else f"{major}{minor}"
    scheme = sysconfig.get_default_scheme() if hasattr(sysconfig, "get_default_scheme") else sysconfig._get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    python_include = sysconfig.get_paths(scheme=scheme)["include"]
    return ([shutil.which("nvcc"), "-O3", "-std=c++17", "-gencode", f"arch=compute_{arch},code=sm_{arch}",
             f"-I{include_path}", f"-I{python_include}",
             "-shared", "-Xcompiler=-fPIC", "-lcuda", cu_path, "-o", so_path]
            + list(extra_flags or []))


def compile_static(pk, schedule_paths: List[str], gpu_tensors: Optional[List[dict]] = None, out_dir: Optional[str] = None,
                   extra_flags: Optional[List[str]] = None, profile: bool = False, device: int = 0, rank: Optional[int] = None,
                   exchange: Optional[tuple] = None, build_only: bool = False) -> Optional[StaticKernel]:
    """  1. read the schedule files; write <out_dir>/layer.cu = generate_code
       2. nvcc it into a Python extension (compile_command) and load it
       3. init_func: every GPU's tensors (gpu_tensors[g] = {name: torch tensor on GPU g}) -> static_init -> static_host_init
    rank: one GPU of a layer built for len(schedule_paths) GPUs, in a process of its own (a serving framework's TP rank):
    gpu_tensors = [this GPU's tensors], exchange = (multicast address, this GPU's address[, every rank's address]) of the
    exchange region the caller allocated over the ranks (2 x the layout's set bytes, zero-filled: exchange_region_bytes), e.g.
    torch symmetric memory (every rank's address: its buffer_ptrs; core.cuh STATIC_AR_TWOSHOT needs them) ->
    init_rank_func -> static_init_rank -> static_host_init_rank
    profile: the timing build (static_harness.Harness.task_times). device: the CUDA device of GPU 0 (GPU g = device + g; a layer
    built for one GPU inside another framework's process: that process's device). MIRAGE_STATIC_BUILD_CACHE (a directory): the
    builds by the md5 of layer.cu, the flags and the kernel templates (code_tag); the same layer.cu (e.g. every KDA layer of a
    model, every rank) is compiled once and copied, and each copy is loaded on its own (its own host state).
    build_only: stop after nvcc (nothing loaded; returns None): a build for pk.target_cc on a GPU of another architecture."""
    num_gpus = len(schedule_paths)
    gpu_tensors = gpu_tensors or [dict(pk._model_tensors)]
    assert len(gpu_tensors) == (1 if rank is not None else num_gpus), "one tensor dict per GPU of this process"
    assert rank is None or (0 <= rank < num_gpus and exchange is not None), "rank: of the layer's GPUs, with the exchange region"
    out_dir = out_dir or os.path.dirname(os.path.abspath(schedule_paths[0]))
    os.makedirs(out_dir, exist_ok=True)

    schedules = []
    for path in schedule_paths:
        with open(path) as f:
            schedules.append(json.load(f))
    cu_path = os.path.join(out_dir, "layer.cu")
    so_path = os.path.join(out_dir, "layer" + sysconfig.get_config_var("EXT_SUFFIX"))
    with open(cu_path, "w") as f:
        f.write(generate_code(pk, schedules, profile))

    command = compile_command(cu_path, so_path, extra_flags, getattr(pk, "target_cc", None))
    cache = os.environ.get("MIRAGE_STATIC_BUILD_CACHE")
    if cache:
        import fcntl
        os.makedirs(cache, exist_ok=True)
        with open(cu_path, "rb") as f:
            h = hashlib.md5(f.read())
        h.update(" ".join(command[1:5] + list(extra_flags or [])).encode())   # -O3 .. the arch, the flags
        h.update(code_tag().encode())
        cached = os.path.join(cache, h.hexdigest() + sysconfig.get_config_var("EXT_SUFFIX"))
        with open(cached + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)   # another process building the same layer: wait for it
            if not os.path.exists(cached):
                print("building the layer:", " ".join(command), flush=True)
                subprocess.check_call(command)
                shutil.copy(so_path, cached + ".tmp")
                os.replace(cached + ".tmp", cached)
            else:
                print(f"the layer from the build cache: {cached}", flush=True)
                shutil.copy(cached, so_path)
    else:
        print("building the layer:", " ".join(command), flush=True)
        subprocess.check_call(command)
    if build_only:
        return None

    spec = importlib.util.spec_from_file_location("__mirage_static_launcher", so_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = [list(tensors.keys()) for tensors in gpu_tensors]
    pointers = [[t.data_ptr() for t in tensors.values()] for tensors in gpu_tensors]
    module.set_device_func(int(device))
    if rank is None:
        module.init_func(names, pointers)
        return StaticKernel(module, num_gpus, cu_path, so_path)
    module.init_rank_func(int(rank), names[0], pointers[0], int(exchange[0]), int(exchange[1]),
                          [int(p) for p in exchange[2]] if len(exchange) > 2 else None)
    return StaticKernel(module, 1, cu_path, so_path)
