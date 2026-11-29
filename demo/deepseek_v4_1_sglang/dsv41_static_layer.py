"""The DeepSeek-V4.1-Flash static layers that dsv41_static_hook.py puts into SGLang (no SGLang import here): one TP rank's
attention (demo/deepseek_v4_1_csa2) and MoE (demo/deepseek_v4_1_moe) of T rows. Each is this rank of a layer on tp GPUs
(ExchangePool: torch symmetric memory over the TP group): the TP all-reduce and mHC's post are in the kernel, so a sublayer
ends in its kernel; every rank's layers must be built before any rank's first launch. Serving build (FLAGS), launch_stream on
the caller's stream with PDL.

  weights  this rank's shard from the checkpoint (the demos' layer_tensors); the MoE's expert bank is its own copy
  caches   bind_pools: the graph tensors rebound to SGLang's own pools (SGLANG_DSV4_KV_LAYOUT=v41_new: the kernels' row bytes):
           the window pool of the layer, the compressed KV and index K pools of its source layer, the compressor's ring.
           StepTables: this step's locations out of SGLang's metadata. So SGLang's prefill fills what the kernels read, and a
           step with another row count runs SGLang's layer on the same state
  sources  a Reuse or Reindex layer reads its source layers' tensors (Source): the same memory
  modules  layers of one kind share one kernel module (_build_shared)
"""
import hashlib
import json
import os
import sys

import torch

ROOT = os.environ.get("DSV41_STATIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.append(os.path.join(ROOT, "demo"))   # the demos as packages: both have a demo.py and a weights.py

from deepseek_v4_1_csa2 import weights as attn_weights    # noqa: E402
from deepseek_v4_1_moe import weights as moe_weights      # noqa: E402


def _load_copy(path: str, name: str, tokens: int):
    """The module at path as sys.modules[name], executed with STATIC_TOKENS = tokens: the demos' and this module's T is
    a module constant, so a process with layers of several T (DSV41_STATIC_T) has one copy of each per T > 8"""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    old = os.environ.get("STATIC_TOKENS")
    os.environ["STATIC_TOKENS"] = str(tokens)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    finally:
        if old is None:
            os.environ.pop("STATIC_TOKENS", None)
        else:
            os.environ["STATIC_TOKENS"] = old
    return mod


TOKENS = int(os.environ.get("STATIC_TOKENS", "8"))   # this module's T (a copy of it: layer_module)
if TOKENS == 8:
    from deepseek_v4_1_csa2 import demo as attn_demo      # noqa: E402
    from deepseek_v4_1_moe import demo as moe_demo        # noqa: E402
else:   # (the package's own demo modules are T = 8's)
    attn_demo = _load_copy(os.path.join(ROOT, "demo", "deepseek_v4_1_csa2", "demo.py"), f"deepseek_v4_1_csa2.demo_t{TOKENS}",
                           TOKENS)
    moe_demo = _load_copy(os.path.join(ROOT, "demo", "deepseek_v4_1_moe", "demo.py"), f"deepseek_v4_1_moe.demo_t{TOKENS}",
                          TOKENS)

T, HID = attn_demo.T, attn_demo.HID
assert T == TOKENS and moe_demo.T == TOKENS
# the attention demo's MoE-demo calls (Engram's kv nodes, their grids) take this T's copy, not the package's module
# by name (T = 8's in a process of several T: DSV41_STATIC_T)
attn_demo.MOE_DEMO = moe_demo


def layer_module(tokens: int):
    """(DSV41_STATIC_T) this module's classes for layers of T = tokens: this module, or its copy of that T (its own demo
    modules; the weights module shared)"""
    if tokens == T:
        return sys.modules[__name__]
    return _load_copy(os.path.abspath(__file__), f"dsv41_static_layer_t{tokens}", tokens)
_readers = {}
# Same-kind layers share one kernel module. Each layer would otherwise be a module of its own (compile_static loads its own
# copy of the .so even from the build cache), so in serving every kernel's code would come from HBM.
# The first layer of a kind builds and loads its module; a later layer whose generated layer.cu, flags,
# device and rank are the same loads nothing and takes that module and its node buffers; before a launch of the module after
# another layer's, the layer rebinds all its graph tensors (static_host_rebind: the buffer slots read by pointer and the tensor
# maps over them; a CUDA graph captures the arguments of its moment). The code is then fetched from HBM once a step and found in
# L2 by the next layers of the kind (the weights stream with evict-first loads). The
# per-SM launch numbers, both buffer sets and the exchange region follow the module's own launches, which the layers make in
# turn.
_SHARED = {}   # md5 of layer.cu, the flags, device, rank and GPU count -> [sk, bufs, info, w] of the first layer built with it
# a graph tensor the module cannot rebind is one of its own buffers: a sharing layer reads the first layer's (aliased in its w);
# only these may be such (anything else, e.g. a state tensor of the layer's own, is an error). y: with the in-kernel
# all-reduce the sum's own buffer (written at its build address); with mHC SGLang takes the sublayer's end from hc_state, and y
# only marks the output (_OUTS in the hook), so every layer of a group returning the first layer's y is the same. x_out: a
# post that computes no next input (the last layer) reads and writes none
SHARE_ALIAS = ("oa_q", "y", "x_out")


# The serving build's flags (include/mirage/static_megakernel): the kernel resets its counters itself and triggers the next
# launch early (PDL); no start barrier (two buffer sets, by the launch's parity); polls without sleeps; mHC's post ends without
# its trailing waits (tasks/hc_post_combine.cuh HCP_FAST_END; not where a later node of the kernel waits on the post)
FLAGS = ("-DSTATIC_RESET_IN_KERNEL", "-DSTATIC_PDL_TRIGGER=1", "-DSTATIC_NO_START_BARRIER", "-DSTATIC_CNT_POLL_NS=0",
         "-DSTATIC_POLL_NS=0", "-DHCP_FAST_END")


def _head_demo():
    """head_demo.py beside this file, whatever sys.path the process has (a bench script elsewhere, the forced boot); T > 8: its
    copy of this T"""
    here = os.path.dirname(os.path.abspath(__file__))
    if T != 8:
        hd = _load_copy(os.path.join(here, "head_demo.py"), f"head_demo_t{T}", T)
    else:
        if here not in sys.path:
            sys.path.insert(0, here)
        import head_demo as hd
    hd.MOE_DEMO = moe_demo   # its head nodes from this T's MoE demo (head_demo.moe_demo_mod)
    return hd


class _ShareHit(Exception):
    def __init__(self, entry):
        super().__init__("module shared")
        self.entry = entry


def backed(v: torch.Tensor, rows: int) -> bool:
    """(DSV41_STATIC_ROWS) v (contiguous) is the first rows of a buffer of at least `rows` rows of its row stride (GLM's
    dsa_static_layer._backed): a kernel bound to it may read past v's rows."""
    rowb = v[0].numel() * v.element_size() if v.dim() > 1 else v.element_size()
    return v.is_contiguous() and v.untyped_storage().nbytes() - v.storage_offset() * v.element_size() >= rows * rowb


def _build_shared(build, *args, **kw):
    """build(*args, **kw) (attn_demo.build / moe_demo.build): (sk, bufs, info, shared). compile_static first generates the
    layer's code; when a module of the same code, flags, device and rank is loaded, the build stops there and returns that
    module and its node buffers (shared: the first layer's w, for _init_binds; else None)."""
    from mirage.mpk import static_megakernel, static_schedule
    orig = static_megakernel.StaticMegakernel.compile_static
    key = []

    def compile_static(self, schedule_paths, gpu_tensors=None, out_dir=None, extra_flags=None, profile=False, device=0,
                       rank=None, exchange=None):
        schedules = []
        for path in schedule_paths:
            with open(path) as f:
                schedules.append(json.load(f))
        h = hashlib.md5(static_schedule.generate_code(self, schedules, profile).encode())
        h.update(repr((list(extra_flags or []), int(device), rank, len(schedule_paths))).encode())
        key.append(h.hexdigest())
        if key[-1] in _SHARED:
            raise _ShareHit(_SHARED[key[-1]])
        return orig(self, schedule_paths, gpu_tensors, out_dir, extra_flags=extra_flags, profile=profile, device=device,
                    rank=rank, exchange=exchange)

    static_megakernel.StaticMegakernel.compile_static = compile_static
    try:
        sk, bufs, info = build(*args, **kw)
    except _ShareHit as e:
        return (*e.entry[:3], e.entry[3])
    finally:
        static_megakernel.StaticMegakernel.compile_static = orig
    _SHARED[key[-1]] = [sk, bufs, info, None]   # (w: set by the layer, _init_binds)
    return sk, bufs, info, None


def _exchange_region(nbytes: int, dev, group):
    """nbytes of torch symmetric memory over the process group, zero-filled (as SGLang's custom_all_reduce_v2 allocates its
    push buffers): (the tensor, its rendezvous handle, the multicast address)."""
    from torch._C._distributed_c10d import _SymmetricMemory
    buf = _SymmetricMemory.empty_strided_p2p((nbytes,), [1], torch.uint8, dev, group.group_name)
    handle = _SymmetricMemory.rendezvous(buf)
    mc = int(handle.multicast_ptr)
    if mc == 0:
        raise RuntimeError("the TP group's symmetric memory has no multicast address (NVLS)")
    buf.zero_()
    return buf, handle, mc


class ExchangePool:
    """The layers' exchange regions in one allocation over the process group (demo/glm53_flash/sglang_moe/moe_static_layer.py):
    `slots` regions of the first one's size, taken in the same order on every rank. It must stay referenced while the layers run."""

    def __init__(self, group, dev, slots: int):
        self.group, self.dev, self.slots, self.taken, self.buf = group, dev, slots, 0, None

    def take(self, nbytes: int) -> tuple:
        """(the multicast address, this GPU's address) of the next region of nbytes."""
        if self.buf is None:
            self.slot = -(-nbytes // 65536) * 65536
            self.buf, self.handle, self.mc = _exchange_region(self.slot * self.slots, self.dev, self.group)
        assert nbytes <= self.slot and self.taken < self.slots, "ExchangePool: more or larger regions than its slots"
        off = self.taken * self.slot
        self.taken += 1
        return self.mc + off, self.buf.data_ptr() + off


def reader(ckpt: str):
    return _readers.setdefault(ckpt, attn_weights.checkpoint_reader(ckpt))


HC = 4   # mHC streams


def mhc_tensors(read, layer: int, kind: str, gamma_name: str, dev, shared: dict = None) -> dict:
    """The tensors of StaticMegakernel.mhc_nodes for one sublayer (kind "attn" or "ffn"): the streams in and out, the mixes'
    weight (fn as bf16 hi | lo rows, padded to 128 rows), base and scale, pre, and with gamma_name the next sublayer's input.
    shared (a layer of another T, DSV41_STATIC_T): its weights (hc_fn_w, hc_small, gamma_next) instead of reading them."""
    z = lambda *shape, dt=torch.bfloat16: torch.zeros(*shape, dtype=dt, device=dev)
    if shared is not None:
        fn_w, small = shared["hc_fn_w"], shared["hc_small"]
    else:
        p = f"layers.{layer}."
        fn, base, scale = (read(p + f"hc_{kind}_{n}").float() for n in ("fn", "base", "scale"))
        hi = fn.bfloat16()
        fn_w = torch.cat([hi, (fn - hi.float()).bfloat16(),
                          torch.zeros(128 - 2 * fn.shape[0], fn.shape[1], dtype=torch.bfloat16)]).to(dev).contiguous()
        small = torch.cat([base, scale]).to(dev).contiguous()
    w = dict(streams=z(T, HC * HID), streams_out=z(T, HC * HID), hc_fn_w=fn_w, hc_small=small,
             h_pre=z(T, HC, dt=torch.float32), x_out=z(T, HID))
    if gamma_name is not None:
        w["gamma_next"] = shared["gamma_next"] if shared is not None else read(gamma_name).bfloat16().to(dev).contiguous()
    return w


class MhcMixin:
    """A static layer whose kernel also runs mHC: the streams it reads, and the state SGLang's next sublayer takes. Also the
    layer's bindings (every rebind goes through _rb; a shared module: _own before a launch)."""

    def _rb(self, name: str, ptr: int):
        """sk.rebind, remembered as this layer's binding; only while this layer holds the module (else _own)."""
        self.binds[name] = ptr
        if getattr(self.sk, "_owner", None) is self:
            self.sk.rebind(name, ptr)

    def _init_binds(self, w: dict, first: dict):
        """This layer's bindings: every graph tensor of w that the module reads by pointer or through a
        tensor map, rebound now (this layer holds the module from here on). first: the w of the layer that built the module
        (None: this one built it, and whatever it cannot rebind is its own). In a sharing layer a tensor the module cannot
        rebind is the first layer's (a node's output, kept at its build address, or unused): allowed for SHARE_ALIAS only,
        and its w takes the first layer's tensor of that name (the one the module writes)."""
        fixed = []
        for name, t in w.items():
            if not torch.is_tensor(t):
                continue
            try:
                self.sk.rebind(name, t.data_ptr())
                self.binds[name] = t.data_ptr()
            except KeyError:
                fixed.append(name)
        bad = [n for n in fixed if n not in SHARE_ALIAS] if first is not None else []
        if bad:
            raise RuntimeError(f"shared module: {type(self).__name__} L{self.layer}: graph tensors the module cannot "
                               f"rebind (a layer's own state or weights would be another layer's): {bad}")
        if first is not None:
            for name in fixed:
                w[name] = first[name]
        else:
            next(v for v in _SHARED.values() if v[0] is self.sk)[3] = w
        self.sk._owner = self

    def _own(self):
        """Before a launch: when another layer holds the module, rebind every tensor of this layer."""
        if getattr(self.sk, "_owner", None) is not self:
            for name, ptr in self.binds.items():
                self.sk.rebind(name, ptr)
            self.sk._owner = self

    def bind_streams(self, R: torch.Tensor):
        """The streams of this step's n <= T rows (n < T, DSV41_STATIC_ROWS: read in place when R is the first rows of a
        buffer of T rows (the kernel reads its idle rows too: a static layer's output), else copied into the layer's own)."""
        n = R.shape[0]
        assert R.is_contiguous() and R.dtype == torch.bfloat16 and R.shape[1:] == (HC, HID) and 0 < n <= T, \
            f"streams {R.shape} {R.dtype}"
        if n == T or backed(R, T):
            ptr = R.data_ptr()
        else:
            own = self.w["streams"]
            own.view(T, HC, HID)[:n].copy_(R)
            ptr = own.data_ptr()
        if self.binds.get("streams") != ptr:
            self._rb("streams", ptr)

    def hc_state(self, next, mhc):
        """deepseek_v4_mhc.HcState of the sublayer's end: R' (with the next layer's Engram in the kernel: R''), pre and, when the
        kernel made it and the next sublayer takes it, its input."""
        w, n = self.w, getattr(self, "rows", T)   # (n < T, DSV41_STATIC_ROWS: this step's live rows)
        return mhc.HcState(w["streams_eg" if "streams_eg" in w else "streams_out"].view(T, HC, HID)[:n], w["h_pre"][:n],
                           mhc.HcNormed(w["x_out"][:n]) if "gamma_next" in w and next is not None else None)


def _bind_x(layer, x: torch.Tensor):
    """Graph tensor x reads SGLang's x when it is contiguous bf16 [T, H] (a CUDA graph captures the address), else a copy.
    A step of n < T rows (DSV41_STATIC_ROWS): x read in place when it is the first rows of a buffer of T rows (a static layer's
    output: the kernel reads its idle rows too), else copied into the first rows of the layer's own."""
    n = x.shape[0]
    ok = x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape[1:] == (HID,) and (n == T or (0 < n < T and backed(x, T)))
    ptr = x.data_ptr() if ok else layer.w["x"].data_ptr()
    if layer.binds.get("x") != ptr:
        layer._rb("x", ptr)
    if not ok:
        layer.w["x"][:n].copy_(x)


class Sources:
    """The state one layer's readers share, by the checkpoint's source lists (model.py L1172): compress_cache and index_k from
    the last kv_source_layers entry, compress_idx from the last index_source_layers entry, candidates from
    candidate_source_layer."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.kv, self.index, self.cand = None, None, None

    def shared(self, layer: int, variant: str) -> dict:
        out = {}
        if variant in ("reuse", "reindex"):
            if self.kv is None:
                raise RuntimeError(f"layer {layer}: its KV source layer is not static (replace the group together)")
            out["compress_cache"] = self.kv["compress_cache"]
        if variant == "reuse":
            if self.index is None:
                raise RuntimeError(f"layer {layer}: its top-k source layer is not static")
            out["compress_idx"] = self.index["compress_idx"]
        if variant == "reindex":
            out["index_k"] = self.kv["index_k"]
            if self.cand is None:
                raise RuntimeError(f"layer {layer}: the candidate source layer is not static")
            out["candidates"] = self.cand["candidates"]
        return out

    def note(self, layer: int, w: dict):
        if layer in self.cfg["kv_source_layers"]:
            self.kv = w
        if layer in self.cfg["index_source_layers"]:
            self.index = w
        if layer == self.cfg["candidate_source_layer"]:
            self.cand = w


class StepTables:
    """One step's locations, one set for all the attention layers (their graph tensors are these): the first layer of a step fills
    them (tables), so no copy kernel sits between two static layers."""

    def __init__(self, dev, caps: dict, check: bool = False):
        self.check = check   # (check mode) each eager fill compared with the same tables by torch ops
        z = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, device=dev)
        self.t = {"positions": z(T), "window_rows": z(T, attn_demo.W), "window_loc": z(T), "req_slots": z(T, dt=torch.int64)}
        self.pages = {r: z(T, cap // 128) for r, cap in caps.items()}   # by compress ratio, entries of 128 rows

    def fill(self, core, positions, req_pool_indices, n: int = T):
        """SGLang's metadata core (DSV4AttnMetadata) of this step of n <= T rows (n < T, DSV41_STATIC_ROWS: rows n .. T - 1
        as SGLang pads a CUDA graph's rows: position 0, request slot 0, KV slot 0, the window's rows 0 then -1, the page
        table's row 0s), in one kernel (fill_tables.py)."""
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        import fill_tables
        fill_tables.fill(self, core, positions, req_pool_indices, T, n)
        if self.check and not torch.cuda.is_current_stream_capturing():
            got = {k: v.clone() for k, v in self.t.items()}
            gp = {r: p.clone() for r, p in self.pages.items()}
            self._fill_torch(core, positions, req_pool_indices, n)
            ok = all(torch.equal(got[k], self.t[k]) for k in got) and all(torch.equal(gp[r], self.pages[r]) for r in gp)
            print(f"[dsv41_static] check: the fused fill equals the torch fill: {ok}", flush=True)
            assert ok, "the fused fill differs from the torch fill"

    def _fill_torch(self, core, positions, req_pool_indices, n: int = T):
        t = self.t
        t["positions"][:n].copy_(positions.view(-1)[:n])
        t["window_rows"][:n].copy_(core.swa_page_indices[:n])
        t["window_loc"][:n].copy_(core.swa_out_cache_loc[:n])
        t["req_slots"][:n].copy_(req_pool_indices[:n])
        pt = core.page_table[:n].to(torch.int32)
        if n < T:   # SGLang's padding rows
            t["positions"][n:].zero_()
            t["window_rows"][n:].fill_(-1)
            t["window_rows"][n:, 0] = 0
            t["window_loc"][n:].zero_()
            t["req_slots"][n:].zero_()
            pt = torch.cat([pt, pt.new_zeros(T - n, pt.shape[1])])
        for r, pages in self.pages.items():
            # SGLang's pages: 256 / r rows; ratio 1 expands to entries of 128 (expand_index_page_table)
            e = (pt[:, :, None] * 2 + torch.arange(2, device=pt.device, dtype=torch.int32)).flatten(1) if r == 1 else pt
            m = min(e.shape[1], pages.shape[1])
            pages[:, :m].copy_(e[:, :m])


class StaticAttn(MhcMixin):
    def __init__(self, layer: int, ckpt: str, rank: int, tp: int, dev, out_root: str, max_pos: int, sources: Sources,
                 exchange_pool: ExchangePool, tables: StepTables, engram_kv: tuple = None, weights_from=None):
        """engram_kv: (kv view, multicast address[, Engram layer, default the next[, rows]]) of
        engram_kv_buffer: this kernel also computes that layer's Engram kv into it (moe_demo.engram_kv_nodes), for the gate in
        the MoE kernel before that layer. rows: {emb: engram_emb_buffer's view, emb_mc: its multicast
        address, and engram_rows_tables' tensors}: the n-gram rows looked up in this kernel too (run's ids each step).
        weights_from: the same layer of another T (StaticAttn of T = 8): its weight tensors, not read
        again (this layer's own: its inputs, outputs and state of T rows)."""
        cfg = sources.cfg
        self.T = T
        self.layer, self.steps, self.binds = layer, 0, {}
        self.variant = attn_weights.variant_of(cfg, layer)
        ratio = cfg["compress_ratios"][layer]
        self.ratio = ratio
        csrc = layer == cfg["candidate_source_layer"]
        rows = (max_pos + 2 + 255) // 256 * 256
        cap = max(((max_pos + 1) // max(ratio, 1) + 255) // 256 * 256, attn_demo.NC)
        sw = weights_from.w if weights_from is not None else None
        lt = {k: sw[k] for k in weights_from.weight_keys} if sw is not None else \
            attn_weights.layer_tensors(reader(ckpt), cfg, layer, tp, rank, rows, dev)
        self.weight_keys = list(lt)
        w = {**lt, **attn_demo.state_tensors(self.variant, ratio, csrc, cap, dev), **sources.shared(layer, self.variant)}
        self.engram = engram_kv is not None
        if self.engram:
            w.update(engram_kv_tensors(reader(ckpt), engram_kv[2] if len(engram_kv) > 2 else layer + 1, tp, rank, dev,
                                       engram_kv[0], sw))
            eg_rows = engram_kv[3] if len(engram_kv) > 3 else None
            if eg_rows is not None:   # the lookup's tensors (eg_ids, eg_emb_mc: stand-ins, rebound below and in run)
                w.update(eg_emb=eg_rows["emb"], eg_emb_mc=torch.zeros_like(eg_rows["emb"]),
                         eg_ids=torch.zeros(T, 24, dtype=torch.int64, device=dev),
                         **{k: eg_rows[k] for k in ("eg_tw", "eg_ts", "eg_starts")})
        w.update({k: v for k, v in tables.t.items() if k in w})
        if "compress_pages" in w:
            w["compress_pages"] = tables.pages[ratio]
        w.update(mhc_tensors(reader(ckpt), layer, "attn", f"layers.{layer}.ffn_norm.weight", dev, sw))
        out = os.path.join(out_root, f"rank{rank}", f"attn{layer}" + (f"_t{T}" if T != 8 else ""))   # (each T its own: its .so)
        flags = list(FLAGS)
        # a token with at most 512 compressed positions (the top-k's KTOP) takes every position: indexer_topk writes the list
        # at once and indexer_score's tasks compute nothing (tasks/indexer_*.cuh). The index layers but the candidate source
        # (full_r1, layer 20: its top-k reads the scores for its candidate blocks). Not at T = 8
        if self.variant in ("full_r2", "reindex") and (T >= 16 or T < 8):
            flags.append("-DIDX_SKIP")
        # the node buffers are torch tensors the kernel writes to: they must stay referenced as long as the layer runs
        rk = dict(num_gpus=tp, rank=rank, exchange_pool=exchange_pool)
        self.sk, self.bufs, self.info, self.shared = _build_shared(attn_demo.build, [w], self.variant, ratio, csrc, 64 // tp,
                                                                   out, extra_flags=flags, device=dev.index, **rk)
        self.w = w
        self._init_binds(w, self.shared)
        if self.engram:   # the gathered kv's multicast address (the stand-in's slot)
            self._rb("eg_kv_mc", engram_kv[1])
            if "eg_tw" in w:
                self._rb("eg_emb_mc", engram_kv[3]["emb_mc"])
        sources.note(layer, w)

    def _launch(self):
        self._own()
        self.sk.launch_stream(torch.cuda.current_stream().cuda_stream, True)

    def bind_pools(self, pool):
        """The caches are SGLang's: its pools' rows have the kernels' bytes and stride (the module comment)."""
        L, v = self.layer, self.variant
        assert pool.kv_layout.value == "v41_new", f"{pool.kv_layout}: run SGLang with SGLANG_DSV4_KV_LAYOUT=v41_new"
        self._rb("window_cache", pool.get_swa_raw_buffer(L).data_ptr())
        if v != "swa":
            assert pool.get_extra_key_layout(L).value == "v41_fp4_new" and pool.get_extra_key_bytes_per_token(L) == 288
            self._rb("compress_cache", pool.get_extra_key_buffer(L).data_ptr())
        if v in ("full_r2", "full_r1", "reindex"):
            assert pool.get_index_k_page_size(self.ratio) == 128 and not pool.low_ratio_index_k_is_split(L)
            self._rb("index_k", pool.get_index_k_with_scale_buffer(L).data_ptr())
        if "cmp_state" in self.w:
            state = pool.get_attention_compress_states(L)
            assert state.ring_size == self.ratio == 2 and state.kv_score_buffer.kv_score.shape[1] == 1024
            self._rb("cmp_state", state.kv_score_buffer.kv_score.data_ptr())

    def run(self, x: torch.Tensor, R: torch.Tensor = None, ids: torch.Tensor = None) -> torch.Tensor:
        """One decode step of n <= T rows: y [n, H] bf16 (the layer's own buffer: the sum over the GPUs). The step's tables are
        filled (StepTables) and x is read where SGLang left it: no copy kernel."""
        self.rows = x.shape[0]   # (n < T: the hook pads the step's tables, x and R are read or copied)
        _bind_x(self, x)
        if R is not None:
            self.bind_streams(R)
        if ids is not None:   # the Engram layer's hash ids [T, 24] int64, rows moe_demo.EG_ROWS_STRIDE apart
            assert ids.dtype == torch.int64 and tuple(ids.shape) == (T, 24) and ids.stride() == (moe_demo.EG_ROWS_STRIDE, 1)
            self.eg_ids_ref = ids
            if self.binds.get("eg_ids") != ids.data_ptr():
                self._rb("eg_ids", ids.data_ptr())
        self._launch()
        self.steps += 1
        return self.w["y"][:self.rows]


def engram_kv_buffer(tp: int, dev, group):
    """One Engram layer's gathered kv: torch symmetric memory over the TP group, [tp T, W] bf16 (GPU
    r's W = 25600 / tp columns at rows [r T, r T + T)), 0xFF-filled (the gate polls it and re-arms it): (its local view, its
    rendezvous handle and buffer (keep them referenced), its multicast address). Collective: every rank in the same order."""
    W = (HC + 1) * HID // tp
    buf, handle, mc = _exchange_region(tp * T * W * 2, dev, group)
    buf.fill_(0xFF)
    return buf.view(torch.bfloat16).view(tp * T, W), (buf, handle), mc


def engram_emb_buffer(tp: int, dev, group):
    """One Engram layer's n-gram rows looked up in the kernel: torch symmetric memory over the TP
    group, [T, 6144] bf16, 0xFF-filled (engram_rows writes it on every GPU, the act_quant polls and re-arms it): (its local
    view, its keep-alive, its multicast address). Collective: every rank in the same order."""
    n = T * 6144 * 2
    buf, handle, mc = _exchange_region(n, dev, group)
    buf.fill_(0xFF)
    return buf.view(torch.bfloat16).view(T, 6144), (buf, handle), mc


def engram_rows_tables(module, tp: int, dev, group) -> dict:
    """SGLang's table of an Engram layer as engram_rows reads it. SGLang's PEER_READ layout (its default on
    one NVLink domain): its own mappings of every rank's shard (w_bias, s_bias, starts [P]: engram_gather_peer's), peer=True:
    every rank reads every row in place. The plain sharded layout: this rank's fp8 rows and e8m0 scales (its
    EngramEmbedding's parameters) and every rank's first row (all-gathered over the TP group: collective)."""
    import torch.distributed as dist
    e = module.embed
    if e.peer is not None:
        assert e.peer.ready and e.peer.w_bias.dtype == torch.int64 and e.peer.starts.numel() == e.peer.w_bias.numel()
        return {"eg_tw": e.peer.w_bias, "eg_ts": e.peer.s_bias, "eg_starts": e.peer.starts, "peer": True}
    assert e.host_table is None and not getattr(e, "_shared", False), \
        "Engram's rows in the kernel: the Engram table in device memory (PEER_READ or sharded)"
    assert e.weight.dim() == 2 and e.scale.dim() == 2 and e.weight.shape[1] == e.dim and e.scale.shape[1] * 32 == e.dim
    lohi = torch.tensor([e.row_start, e.row_start + e.rows], dtype=torch.int64, device=dev)
    parts = [torch.zeros_like(lohi) for _ in range(tp)]
    dist.all_gather(parts, lohi, group=group)
    parts = [p.tolist() for p in parts]
    assert all(parts[r][1] == parts[r + 1][0] for r in range(tp - 1)), f"Engram table shards {parts}"
    starts = [p[0] for p in parts] + [parts[-1][1]]
    return {"eg_tw": e.weight.data.view(torch.uint8), "eg_ts": e.scale.data.view(torch.uint8),
            "eg_starts": torch.tensor(starts, dtype=torch.int64, device=dev), "peer": False}


def engram_kv_tensors(read, layer: int, tp: int, rank: int, dev, kv: torch.Tensor, shared: dict = None) -> dict:
    """moe_demo.engram_kv_nodes' tensors in the attention kernel before layer `layer`'s Engram: the wkv
    shard (as engram_tensors), the n-gram rows' buffer, kv (engram_kv_buffer's view) and eg_kv_mc (a stand-in of kv's shape:
    the layer rebinds it to kv's multicast address)."""
    w = {k: v for k, v in engram_tensors(read, layer, tp, rank, dev, shared).items() if k in ("eg_wkv", "eg_wkv_scales", "eg_emb")}
    w.update(eg_kv=kv, eg_kv_mc=torch.zeros_like(kv))
    return w


def engram_tensors(read, layer: int, tp: int, rank: int, dev, shared: dict = None) -> dict:
    """The Engram tensors of layer `layer` (inference/model.py Engram), GPU rank of tp:
    the wkv weight's rows [r W, r W + W) of 25600 (W = 25600 / tp; e4m3 bytes, its 32 x 32 block scales as gemm_fp8_tile's
    chunks), q_weight x k_weight in fp32 ([HC, dim], as the official multiplies them), the gathered n-gram rows' buffer
    (eg_emb, bound to SGLang's gather output each step) and R'' (streams_eg)."""
    if shared is not None:   # (a layer of another T: its weights; shared["eg_qk"] only in a MoE layer's)
        z = lambda n: torch.zeros(T, n, dtype=torch.bfloat16, device=dev)
        w = {k: shared[k] for k in ("eg_wkv", "eg_wkv_scales", "eg_qk") if k in shared}
        return {**w, "eg_emb": z(6144), "streams_eg": z(HC * HID)}
    from mirage.mpk.static_megakernel import w8_scale_chunks
    p = f"layers.{layer}.engram."
    wkv, sc = read(p + "wkv.weight"), read(p + "wkv.scale")
    n = wkv.shape[0] // tp
    assert wkv.shape[0] == (HC + 1) * HID and n % 128 == 0, f"Engram wkv {tuple(wkv.shape)}"
    rows = slice(rank * n, rank * n + n)
    w = {"eg_wkv": wkv[rows].contiguous().view(torch.uint8),
         "eg_wkv_scales": w8_scale_chunks(sc[rank * n // 32:(rank * n + n) // 32].contiguous()),
         "eg_qk": read(p + "q_weight").float() * read(p + "k_weight").float(),
         "eg_emb": torch.zeros(T, wkv.shape[1], dtype=torch.bfloat16),
         "streams_eg": torch.zeros(T, HC * HID, dtype=torch.bfloat16)}
    return {k: v.to(dev).contiguous() for k, v in w.items()}


class StaticMoE(MhcMixin):
    def __init__(self, layer: int, ckpt: str, rank: int, tp: int, dev, out_root: str, exchange_pool: ExchangePool,
                 norm_next: bool = False, engram: bool = False, gamma_name: str = None, engram_kv: torch.Tensor = None,
                 head: bool = False, weights_from=None):
        """engram (no next input): the next layer's Engram gate in this kernel after the post (moe_demo.engram_nodes), on the kv
        that the attention kernel before computed into engram_kv; SGLang then takes R'' (hc_state) and skips its own
        (dsv41_static_hook). head (the last layer, norm_next): the LM head in this kernel after the post's next input
        (moe_demo.head_nodes). weights_from: the same layer of another T (StaticMoE of T = 8): its weight tensors (the expert
        bank too), not read again."""
        self.layer, self.steps, self.binds, self.T = layer, 0, {}, T
        read = reader(ckpt)
        sw = weights_from.w if weights_from is not None else None
        if sw is not None:
            w = {k: sw[k] for k in weights_from.weight_keys}
        else:
            w = moe_weights.layer_tensors(read, layer, tp, rank, dev)
            w.update(moe_weights.routed_tensors(read, layer, tp, [rank], dev)[0])
        self.weight_keys = list(w)
        w["x"] = torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)
        w["y"] = torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)
        gn = gamma_name or f"layers.{layer + 1}.attn_norm.weight"   # (the last layer with the head: norm.weight)
        w.update(mhc_tensors(read, layer, "ffn", gn if norm_next else None, dev, sw))
        self.engram = engram
        if engram:   # kv from the attention kernel before: the gate only
            assert not norm_next and engram_kv is not None, "the Engram gate: no next input, the kv of the attention kernel"
            eg = engram_tensors(read, layer + 1, tp, rank, dev, sw)
            w.update({"eg_qk": eg["eg_qk"], "streams_eg": eg["streams_eg"], "eg_kv": engram_kv})
        self.head = head
        if head:
            head_demo = _head_demo()
            assert norm_next, "the head in the MoE kernel: mHC's post computes its input (norm.weight)"
            hw = head_demo.head_tensors(read, tp, rank, dev, sw)
            w.update({k: hw[k] for k in ("head_w", "logits", "head_ids") if k in hw})
        out = os.path.join(out_root, f"rank{rank}", f"moe{layer}" + (f"_t{T}" if T != 8 else ""))
        flags = list(FLAGS)
        if engram or head:   # the gate / the head's GEMM waits on the post's counter: a release (tasks/engram_gate.cuh)
            flags.remove("-DHCP_FAST_END")
        if head:   # its GEMM tasks behind the experts prefill their weights before the wait; the post's x (generic stores)
            # before the GEMM's TMA reads (tasks/gemm_tile.cuh)
            flags += ["-DGEMM_RELAID_PREFILL", "-DGEMM_ACT_PROXY_FENCE"]
        rk = dict(num_gpus=tp, rank=rank, exchange_pool=exchange_pool)
        self.sk, self.bufs, self.info, self.shared = _build_shared(moe_demo.build, [w], out, extra_flags=flags, device=dev.index,
                                                                   **rk)   # (bufs: as StaticAttn)
        self.w, self.out, self.flags, self.dev_index = w, out, flags, dev.index   # (rows_variant builds with these)
        self.build_kw, self.variants = dict(num_gpus=tp, rank=rank), {}
        self._init_binds(w, self.shared)

    def run(self, x: torch.Tensor, R: torch.Tensor = None) -> torch.Tensor:
        """One decode step of n <= T rows (n < T: a build of n live rows, rows_variant, or this one with its idle rows routed):
        y [n, H] bf16 (the layer's own buffer: the sum over the GPUs)."""
        self.rows = x.shape[0]
        _bind_x(self, x)
        if R is not None:
            self.bind_streams(R)
        self._own()
        self.sk.launch_stream(torch.cuda.current_stream().cuda_stream, True)
        self.steps += 1
        return self.w["y"][:self.rows]

    def rows_variant(self, rows: int, exchange_pool: ExchangePool = None):
        """(DSV41_STATIC_ROWS) this layer's decode build of `rows` < T live rows: the same tensors (w: weights and
        inputs shared, one of the two runs a step), its idle rows not routed (moe_demo.build_graph valid_rows: their pairs row
        0's experts at weight 0, so no expert outside the live rows' is streamed); its own kernel, node buffers and exchange
        region."""
        v = object.__new__(StaticMoE)
        v.__dict__.update({k: val for k, val in self.__dict__.items() if k not in ("sk", "bufs", "info", "shared", "binds",
                                                                                  "variants", "steps")})
        v.steps, v.binds, v.live_rows = 0, {}, rows
        rk = dict(num_gpus=self.build_kw["num_gpus"], rank=self.build_kw["rank"], exchange_pool=exchange_pool)
        v.sk, v.bufs, v.info, v.shared = _build_shared(moe_demo.build, [self.w], self.out + f"_r{rows}",
                                                       extra_flags=self.flags, device=self.dev_index, valid_rows=rows, **rk)
        v._init_binds(self.w, v.shared)
        return v
