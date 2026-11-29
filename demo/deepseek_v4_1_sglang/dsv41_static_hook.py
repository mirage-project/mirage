"""Run DeepSeek-V4.1-Flash's decode steps of an SGLang server on the static megakernel, or check the layers against SGLang's.

boot/sitecustomize.py imports this module when DSV41_STATIC_ATTN or DSV41_STATIC_MOE is set (layer ids, or "all"). Every static
layer is one kernel that ends its sublayer: the TP all-reduce and mHC's post are in the kernel (dsv41_static_layer), and the
layers read and write SGLang's own pools (bind_pools; SGLANG_DSV4_KV_LAYOUT=v41_new), so a step of another row count runs
SGLang's layer on the same state. It patches:
  ModelRunner.init_cuda_graphs  first, builds this rank's chosen layers of T = 8 and DSV41_STATIC_T, and the MoE layers' builds
                                of DSV41_STATIC_ROWS live rows
  MQALayer.forward              a decode step of n rows: one launch of the layer of the smallest T >= n (the rows past n idle,
                                as SGLang pads a CUDA graph) instead of SGLang's attention
  DeepseekV2MoE.forward         the same for the MoE (n < 8 on the layer of T = 8: the build of n live rows, if any)
  HcReadCall.read, run_attn_post, run_moe_post   the streams a static sublayer starts from, and the state it ends with
  EngramHasher.forward, Engram.forward           the step's hash ids, for the kernels before an Engram layer (the attention
                                kernel looks its n-gram rows up and computes its kv, the MoE kernel gates), and the kernel's R''
  mhc_combine, the final norm, LogitsProcessor._get_logits and the greedy sampler   with every layer static, the last MoE
                                kernel computes the head's input, the logits and each token's greedy next token

check (DSV41_STATIC_CHECK=1; eager runs): SGLang's layer first, then the static one on the same input; printed by rank 0 for
DSV41_STATIC_CHECK_STEPS steps: the static outputs' relRMS against SGLang's. DSV41_STATIC_KEEP=sgl (the default in check mode)
passes SGLang's output on, static the static layer's.
Env: DSV41_STATIC_ATTN, DSV41_STATIC_MOE, DSV41_STATIC_T (default 1,2,4,16,32,64), DSV41_STATIC_ROWS (default 1,2,4),
DSV41_STATIC_CKPT (a directory with inference/config.json and the shards, default the server's model path),
DSV41_STATIC_OUT (build directory), DSV41_STATIC_MAX_POS (the largest position, default 4607), DSV41_STATIC_ROOT,
DSV41_STATIC_CHECK, DSV41_STATIC_CHECK_STEPS, DSV41_STATIC_KEEP.
"""
import os
import time

import torch
import dsv41_static_layer as _L8   # noqa: E402  (the layers of T = 8; larger T: its copies, layer_module)
from dsv41_static_layer import ROOT, T, attn_weights, layer_module   # noqa: E402
from sglang.srt.model_executor import model_runner as _mr
from sglang.srt.models import deepseek_v2 as _dv2
from sglang.srt.models import deepseek_v4 as _v4
from sglang.srt.models import deepseek_v4_boundary as _bd
from sglang.srt.models import deepseek_v4_mhc as _mhc


def _ids(name):
    v = os.environ.get(name, "").strip()
    return set() if not v else None if v == "all" else {int(x) for x in v.split(",") if x.strip()}


ATTN, MOE = _ids("DSV41_STATIC_ATTN"), _ids("DSV41_STATIC_MOE")   # None: every layer
CHECK = os.environ.get("DSV41_STATIC_CHECK", "0") != "0"
CHECK_STEPS = int(os.environ.get("DSV41_STATIC_CHECK_STEPS", "3"))   # check mode: the steps printed per sublayer
# The LM head in the last MoE kernel (StaticMoE head=True, moe_demo.head_nodes) when every layer is static: that kernel's post
# computes the head's input (the streams' collapse with its FFN pre, then the final norm, as it computes a next attention's
# input), its GEMM tasks run on the SMs free after their experts, and its gather also stores each token's greedy next token
# (torch.argmax's rules over its own logits), which the decode graphs' replays hand to the sampler (SGLang's in-graph greedy
# helper's rules). SGLang's mhc_combine and final norm (patched) pass that input on, LogitsProcessor._get_logits the logits
HEAD = ATTN is None and MOE is None
# DSV41_STATIC_ROWS: decode steps of n < T rows run the static layers too (GLM-5.3-Flash's way, #821): SGLang's own CUDA graphs
# of those batch sizes, unchanged; the static layers of T rows read the n rows, their idle rows as SGLang pads a graph
# (StepTables.fill: position 0, request slot 0, KV slot 0); the MoE layers get a build of n live rows for each n listed (its
# idle rows not routed: no expert outside the live rows'); a step of n rows without one runs the T build, its idle rows routed.
# A step of T rows runs exactly the T build
ROWS = sorted({int(x) for x in os.environ.get("DSV41_STATIC_ROWS", "1,2,4").split(",") if x.strip()})
assert all(0 < r < 8 for r in ROWS), f"DSV41_STATIC_ROWS {ROWS}: live-row builds below T"
SMALL = bool(ROWS)
# DSV41_STATIC_T: the static layers also of these T (GLM-5.3-Flash's way, #821): a decode step of n rows runs the layers of
# the smallest T >= n, the rows past n idle (padded as SGLang pads a CUDA graph, StepTables.fill); the same weights, each T its
# own kernels, buffers and exchange regions (dsv41_static_layer.layer_module: the modules of that T). 1, 2, 4: a small step's
# own layers (attention and MoE of that many rows) in place of the 8-row ones with idle rows
TS = sorted({int(x) for x in os.environ.get("DSV41_STATIC_T", "1,2,4,16,32,64").split(",") if x.strip()})
assert all(t in (1, 2, 4, 16, 32, 64) for t in TS), f"DSV41_STATIC_T {TS}: of 1, 2, 4, 16, 32, 64"
_STATE_SETS = {}   # T != 8 -> its state (as _STATE's tables, first, head_moe, head, eg_hosts, ids_pad)


def _T_of(rows: int):
    """The T of the layers a decode step of `rows` rows runs on (the smallest T >= rows), or None"""
    return next((t for t in sorted([T] + TS) if rows <= t), None)


def _pick(sub, rows: int):
    """sub's static layer for a decode step of `rows` rows (sub: a decoder layer's self_attn or mlp), or None"""
    t = _T_of(rows)
    return getattr(sub, "_dsv41", None) if t == T else getattr(sub, "_dsv41_t", {}).get(t)


def _set(tok: int) -> dict:
    """The per-T state of the layers of T = tok"""
    return _STATE if tok == T else _STATE_SETS[tok]


def _ok_rows(rows: int) -> bool:
    """A decode step of this many rows runs the static layers: T, or with DSV41_STATIC_ROWS (and not in check mode) 1 .. T;
    with DSV41_STATIC_T up to its largest T, on the layers of the smallest T that holds the rows (check mode: exactly one of
    them)."""
    t = _T_of(rows)
    if t is None or rows <= 0:
        return False
    return rows == t or (not CHECK and (t != T or SMALL or (bool(TS) and TS[0] < T)))


KEEP = os.environ.get("DSV41_STATIC_KEEP", "sgl" if CHECK else "static")
OUT = os.environ.get("DSV41_STATIC_OUT", os.path.join(ROOT, "build", "sgl_static_dsv41"))
MAX_POS = int(os.environ.get("DSV41_STATIC_MAX_POS", "4607"))
os.environ.setdefault("MIRAGE_STATIC_BUILD_CACHE", os.path.join(OUT, "cache"))
_orig_init = _mr.ModelRunner.init_cuda_graphs
_orig_attn = _v4.MQALayer.forward
_orig_moe = _dv2.DeepseekV2MoE.forward
_STATE = {"tp_group": None, "started": False, "serving": False}   # serving: past init_cuda_graphs (SGLang's warmup and
                                                                  # autotune run dummy prefill and decode steps there)


def _rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _log(msg):
    print(f"[dsv41_static rank {_rank()} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _relrms(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _active():
    """Past SGLang's warmup and autotune, or a CUDA graph being captured (a capture may run inside init_cuda_graphs)."""
    return _STATE["serving"] or torch.cuda.is_current_stream_capturing()


def _chosen(ids, layer):
    return ids is None or layer in ids


def _put(sub, name: str, tok: int, st):
    """sub.<name> = st for T = 8 (as before); for a larger T sub.<name>_t[tok] (DSV41_STATIC_T)"""
    if tok == T:
        setattr(sub, name, st)
    else:
        if not hasattr(sub, name + "_t"):
            setattr(sub, name + "_t", {})
        getattr(sub, name + "_t")[tok] = st


def _build_set(self, Lm, S: dict, layers: list, cfg: dict, ckpt: str, rank: int, tp: int, dev, base: dict):
    """This rank's chosen static layers of one T: Lm = dsv41_static_layer (T = 8) or its copy of a larger T (layer_module,
    DSV41_STATIC_T); S its state (_STATE for T = 8, _STATE_SETS[T] else); base {layer: (attention, MoE) of T = 8} (a larger T
    takes their weights) or {}"""
    tok = Lm.T
    tag = "" if tok == T else f" (T {tok})"
    sources = Lm.Sources(cfg)
    attn_pool = Lm.ExchangePool(_STATE["tp_group"], dev, len(layers))
    live = [r for r in ROWS if _T_of(r) == T] if tok == T else []   # (a step of r rows with layers of its own T: no build)
    moe_pool = Lm.ExchangePool(_STATE["tp_group"], dev, len(layers) * (1 + len(live)))   # (+ the
    # live-row variants)
    self._dsv41_pools = self._dsv41_pools + (attn_pool, moe_pool)   # the exchange regions: alive as long as the layers
    caps = {r: max(((MAX_POS + 1) // r + 255) // 256 * 256, 512) for r in set(cfg["compress_ratios"]) if r in (1, 2)}   # (the
    # caps by ratio as StaticAttn's)
    steps = S["tables"] = Lm.StepTables(dev, caps, check=CHECK)
    S["first"] = next((lay.layer_id for lay in layers if _chosen(ATTN, lay.layer_id)), None)
    # Engram: the attention kernel of the layer before an Engram layer computes that layer's kv (the wkv GEMM and the gather,
    # on its idle SMs while sparse_attn's inputs are computed) into a symmetric buffer (engram_kv_buffer) and looks its n-gram
    # rows up (engram_rows: each rank's rows of SGLang's own table, by multicast into every rank's buffer; the act_quant polls
    # them); the MoE kernel after it only gates. Layer 14's kv in attention layer 1's kernel: a reuse kernel (L13) has no idle
    # SMs for it
    egkv = {}    # the MoE layer before an Engram layer -> its gathered kv (view, multicast address)
    eghost = {}  # the attention layer that computes an Engram layer's kv -> (view, multicast address, Engram layer, rows)
    host = {14: 1}
    for lay in layers:
        L = lay.layer_id
        if L + 1 < len(layers) and layers[L + 1].engram is not None and _chosen(ATTN, L) and _chosen(MOE, L):
            view, keep, mc = Lm.engram_kv_buffer(tp, dev, _STATE["tp_group"])
            egkv[L] = (view, mc)
            a = host.get(L + 1, L)
            if not _chosen(ATTN, a):   # (a run of some layers only: the layer before)
                a = L
            assert a <= L and a not in eghost, f"Engram L{L + 1}: its kv in attention layer {a}"
            rows = Lm.engram_rows_tables(layers[L + 1].engram, tp, dev, _STATE["tp_group"])   # (collective: every rank in
            # the same order)
            if rows["peer"]:   # (each rank reads every row in place: its own buffer, 0xFF for the polls)
                ev = torch.full((tok, 6144), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
                rows.update(emb=ev, emb_mc=ev.data_ptr())
            else:
                ev, ekeep, emc = Lm.engram_emb_buffer(tp, dev, _STATE["tp_group"])
                rows.update(emb=ev, emb_mc=emc)
                self._dsv41_pools = self._dsv41_pools + (ekeep,)
            eghost[a] = (view, mc, L + 1, rows)
            _log(f"Engram L{L + 1}{tag}: its rows looked up in attention L{a}'s kernel "
                 f"({'PEER_READ: in place' if rows['peer'] else 'sharded: multicast'})")
            self._dsv41_pools = self._dsv41_pools + (keep,)
    for lay in layers:
        L = lay.layer_id
        if _chosen(ATTN, L):
            sa = Lm.StaticAttn(L, ckpt, rank, tp, dev, OUT, MAX_POS, sources, attn_pool, steps, engram_kv=eghost.get(L),
                               weights_from=base.get(L, (None, None))[0])
            _put(lay.self_attn, "_dsv41", tok, sa)
            if L in eghost:
                sa.eg_mod = layers[eghost[L][2]].engram
                S.setdefault("eg_hosts", []).append(sa)
                _log(f"attention L{L}{tag}: layer {eghost[L][2]}'s Engram kv in its kernel")
            _ATTNS.append(sa)
            sa.bind_pools(self.token_to_kv_pool)
            _log(f"attention L{L}{tag} ({sa.variant}) ready, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB free")
        if _chosen(MOE, L):
            ex = lay.mlp.experts
            if int(getattr(ex, "moe_ep_size", 1)) != 1:
                raise RuntimeError("the static MoE is one TP shard of every expert: run SGLang with ep_size 1")
            # the next sublayer's input in the kernel unless Engram rewrites the streams first or the head reads them
            norm_next = L + 1 < len(layers) and layers[L + 1].engram is None
            eg = L in egkv   # the next layer's Engram gate in this kernel (on the kv of the attention kernel above)
            head = HEAD and L + 1 == len(layers)   # the last layer: its post computes the head's input
            pool = moe_pool
            if head:   # (its exchange region holds the head's rows too: larger than the pool's slots)
                pool = Lm.ExchangePool(_STATE["tp_group"], dev, 1)
                self._dsv41_pools = self._dsv41_pools + (pool,)
            sm = Lm.StaticMoE(L, ckpt, int(ex.moe_tp_rank), int(ex.moe_tp_size), dev, OUT, pool, norm_next=norm_next or head,
                              engram=eg, gamma_name="norm.weight" if head else None, engram_kv=egkv[L][0] if eg else None,
                              head=head, weights_from=base.get(L, (None, None))[1])
            _put(lay.mlp, "_dsv41", tok, sm)
            if head:
                S["head_moe"] = sm
            if eg:   # the next layer's Engram module: its forward passes R'' on
                sm.eg_mod = layers[L + 1].engram
                _put(layers[L + 1].engram, "_dsv41_moe", tok, sm)
                _log(f"MoE L{L}{tag}: layer {L + 1}'s Engram gate in its kernel")
            for r in live:   # its decode builds of r live rows, the same tensors
                vpool = pool
                if head:
                    vpool = Lm.ExchangePool(_STATE["tp_group"], dev, 1)
                    self._dsv41_pools = self._dsv41_pools + (vpool,)
                sm.variants[r] = sm.rows_variant(r, vpool)
            if live and L == 0:
                _log(f"MoE: decode builds of {live} live rows beside the {T}-row one")
            _OUTS.add(sm.w["y"].data_ptr())
            _log(f"MoE L{L}{tag} ready, shared expert TP1 {getattr(lay.mlp, '_shared_expert_tp1', '?')}, "
                 f"{torch.cuda.mem_get_info()[0] / 2**30:.1f} GB free")


def _init_cuda_graphs(self, *args, **kwargs):
    if not getattr(self, "_dsv41_built", False) and not getattr(self, "is_draft_worker", False):
        self._dsv41_built = True
        from sglang.srt.distributed.parallel_state import get_tp_group
        from sglang.srt.runtime_context import get_parallel
        ckpt = os.environ.get("DSV41_STATIC_CKPT", self.server_args.model_path)
        cfg = attn_weights.model_config(ckpt)
        rank, tp = int(get_parallel().attn_tp_rank), int(get_parallel().attn_tp_size)
        dev = torch.device("cuda", torch.cuda.current_device())
        _STATE["tp_group"] = get_tp_group().device_group
        layers = sorted((m for m in self.model.modules() if isinstance(m, _v4.DeepseekV4CudaDecoderLayer)),
                        key=lambda m: m.layer_id)
        self._dsv41_pools = ()   # the exchange regions: alive as long as the layers
        _build_set(self, _L8, _STATE, layers, cfg, ckpt, rank, tp, dev, {})
        base = {lay.layer_id: (getattr(lay.self_attn, "_dsv41", None), getattr(lay.mlp, "_dsv41", None)) for lay in layers}
        for tok in TS:   # (DSV41_STATIC_T) the layers of each larger T: the same weights, their own kernels and buffers
            _build_set(self, layer_module(tok), _STATE_SETS.setdefault(tok, {}), layers, cfg, ckpt, rank, tp, dev, base)
        if HEAD:   # (the head's nodes in the last MoE kernel: its logits buffer)
            for S in [_STATE] + [_STATE_SETS[t] for t in TS]:
                S["head"] = S["head_moe"]
            fn = getattr(getattr(self.model, "model", None), "norm", None)
            if fn is None:
                raise RuntimeError("the LM head in the kernel: no final norm at model.model.norm")
            _patch_final_norm(fn)
            _log(f"LM head static, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB free")
        hasher = getattr(getattr(self.model, "model", None), "engram_hasher", None)
        if hasher is not None:   # a step of n < T rows: its Engram hash ids in the first rows of T (_attn_forward). Made here,
            # zero-filled, before the captures: one made in a capture is graph pool memory whose zero fill runs only in that
            # graph's replays, so another graph's idle rows would read whatever is there as rows of the table
            for tok, S in [(T, _STATE)] + [(t, _STATE_SETS[t]) for t in TS]:
                S["ids_pad"] = torch.zeros(tok, *hasher.offsets.shape, dtype=torch.int64, device=dev)
        torch.cuda.synchronize()
        # every rank's layers built (each fills its copy of the exchange regions) before any first launch
        torch.distributed.barrier(group=_STATE["tp_group"])
    out = _orig_init(self, *args, **kwargs)
    _STATE["serving"] = True
    return out


def _attn_forward(self, x, positions, forward_batch, x_quant=None, defer_all_reduce=False):
    st = getattr(self, "_dsv41", None)
    if st is None or not _active():
        return _orig_attn(self, x, positions, forward_batch, x_quant, defer_all_reduce)
    mode, rows = forward_batch.forward_mode, x.shape[0]
    sd = _pick(self, rows) if mode.is_decode() and _T_of(rows) not in (T, None) else st   # (the layer of the smallest T >= rows)
    if sd is not None and mode.is_decode() and _ok_rows(rows) and defer_all_reduce:
        st, S = sd, _set(sd.T)
        if st.layer == S["first"]:
            fm = _v4.get_attn_backend().forward_metadata
            S["tables"].fill(getattr(fm, "core_attn_metadata", None) or fm.core_metadata, positions,
                             forward_batch.req_pool_indices[:rows], rows)
        if not _STATE["started"]:
            capturing = torch.cuda.is_current_stream_capturing()
            _log(f"first static decode step (L{st.layer}): " + ("in a CUDA graph capture" if capturing else
                                                                f"positions {positions.view(-1).tolist()}"))
        _STATE["started"] = True
        # the kernel ends the sublayer: run_attn_post (patched) takes its streams and next input
        out = _orig_attn(self, x, positions, forward_batch, x_quant, defer_all_reduce) if CHECK else None
        eg_ids = None
        if getattr(st, "engram", False):   # the kernel looks the next Engram layer's n-gram rows up: only the ids
            ids = _STATE.get("hash_ids")
            assert ids is not None and ids.shape[0] == rows, "no Engram hash ids of this step (EngramHasher.forward)"
            if rows < st.T:   # (the ids of T rows; the rows past n hold 0 or a larger step's ids, rows of the table either way)
                pad = S["ids_pad"]
                pad[:rows].copy_(ids)
                ids = pad
            eg_ids = ids[:, st.eg_mod.layer_hash_index]
        y = st.run(x, st.R, ids=eg_ids)
        st.R = None
        _STATE["pending"] = st
        return out if CHECK else _mhc.AttnOutput(y)
    return _orig_attn(self, x, positions, forward_batch, x_quant, defer_all_reduce)


def _moe_forward(self, hidden_states, forward_batch=None, *args, **kwargs):
    st = getattr(self, "_dsv41", None)
    rows = hidden_states.shape[0]
    if st is not None and _T_of(rows) not in (T, None):   # (the layer of the smallest T >= rows)
        st = _pick(self, rows)
    if st is None or not _active() or forward_batch is None or not forward_batch.forward_mode.is_decode() or \
            not _ok_rows(rows):
        return _orig_moe(self, hidden_states, forward_batch, *args, **kwargs)
    if not _ATTNS and not _STATE.get("moe_started"):   # (no static attention on this rank: the MoE layers report the first step)
        _STATE["moe_started"] = True
        _log(f"first static decode step (L{st.layer}): " + ("in a CUDA graph capture" if torch.cuda.is_current_stream_capturing()
                                                             else "eager") + " [MoE layers only]")
    # the kernel ends the sublayer: run_moe_post (patched) takes its streams and next input
    x = hidden_states.clone() if CHECK else hidden_states   # (SGLang's experts may write their output into x)
    out = _orig_moe(self, hidden_states, forward_batch, *args, **kwargs) if CHECK else None
    v = st.variants.get(rows, st) if rows < st.T else st   # (the build of these live rows, if any)
    y = v.run(x, st.R)
    if st.engram:
        st.eg_fresh = True   # (this forward's R'': the next Engram layer's forward passes it on, check mode compares it)
    st.R = None
    _STATE["pending"] = v
    return out if CHECK else y


_OUTS = set()   # data_ptr() of the static MoE layers' y (the sum: the all-reduce is in the kernel)
_ATTNS = []     # the static attention layers of this rank


_orig_moe_prepare = _bd.MoeTransport.prepare_output


def _moe_prepare(self, hidden_states):
    """MoeTransport.prepare_output: a static layer's y is already the sum."""
    if isinstance(hidden_states, torch.Tensor) and hidden_states.data_ptr() in _OUTS:
        self.input = None
        return hidden_states
    return _orig_moe_prepare(self, hidden_states)


from sglang.srt.layers import engram as _eg  # noqa: E402
_orig_hasher = _eg.EngramHasher.forward
_orig_engram = _eg.Engram.forward


def _hasher_forward(self, input_ids, forward_batch):
    out = _orig_hasher(self, input_ids, forward_batch)
    _STATE["hash_ids"] = out   # (this step's: the attention kernel before an Engram layer looks its rows up with them)
    return out


def _engram_forward(self, x, hash_ids, forward_batch=None, *, input_ids, cp_all_tokens=False):
    st = getattr(self, "_dsv41_moe", None)
    for c in getattr(self, "_dsv41_moe_t", {}).values():   # (DSV41_STATIC_T: the layer whose R'' this x is)
        if x.data_ptr() == c.w["streams_eg"].data_ptr():
            st = c
    fresh = st is not None and getattr(st, "eg_fresh", False)
    if st is not None:
        st.eg_fresh = False
    if fresh and CHECK and st.steps <= CHECK_STEPS and x.shape[0] == st.T:   # SGLang's Engram on the kernel's R'
        # (every rank: its gather may be a collective), R'' compared on rank 0
        ref = _orig_engram(self, st.w["streams_out"].view(st.T, -1, x.shape[-1]).clone(), hash_ids, forward_batch,
                           input_ids=input_ids, cp_all_tokens=cp_all_tokens)
        torch.cuda.synchronize()
        got = st.w["streams_eg"].view(ref.shape)
        if _rank() == 0:
            _log(f"check Engram L{st.layer + 1} step {st.steps}: R'' relRMS static vs SGLang {_relrms(got, ref):.3e}, "
                 f"equal bits {(got.view(torch.int16) == ref.view(torch.int16)).float().mean().item():.4f}, "
                 f"|R'' - R'| relRMS {_relrms(got, st.w['streams_out'].view(ref.shape)):.3e} (SGLang's: "
                 f"{_relrms(ref, st.w['streams_out'].view(ref.shape)):.3e})")
    if st is None or x.data_ptr() != st.w["streams_eg"].data_ptr() or not (fresh or torch.cuda.is_current_stream_capturing()):
        # (not the kernel's R'' of this forward: SGLang's Engram)
        return _orig_engram(self, x, hash_ids, forward_batch, input_ids=input_ids, cp_all_tokens=cp_all_tokens)
    return x


_eg.EngramHasher.forward = _hasher_forward
_eg.Engram.forward = _engram_forward


def _head_of(t):
    """(the LM head in the kernel) the state (_STATE or a larger T's) whose last MoE kernel's streams (mhc_combine) or head input (the final
    norm) t is, or None"""
    for S in [_STATE] + list(_STATE_SETS.values()):
        st = S.get("head_moe")
        if st is not None and t.data_ptr() in (st.w["streams_out"].data_ptr(), st.w["x_out"].data_ptr()) and \
                _ok_rows(t.shape[0]) and t.shape[0] <= st.T:
            return S
    return None


def _head_x(t):
    """(the LM head in the kernel) the last MoE kernel's head input when t is its streams (mhc_combine) or that input (the final norm)."""
    S = _head_of(t)
    return None if S is None else S["head_moe"].w["x_out"][:t.shape[0]]


def _head_by_logits(lg):
    """(the LM head in the kernel) the head layer (of any T) whose logits buffer lg is, or None"""
    for S in [_STATE] + list(_STATE_SETS.values()):
        hd = S.get("head")
        if hd is not None and lg.data_ptr() == hd.w["logits"].data_ptr():
            return hd
    return None


def _patch_final_norm(norm):
    orig = norm.forward

    def forward(x, *args, **kwargs):
        hx = _head_x(x)
        if hx is not None and x.data_ptr() == hx.data_ptr() and not args and not kwargs:
            return x   # (the kernel's post applied the final norm)
        return orig(x, *args, **kwargs)
    norm.forward = forward


if HEAD:
    from sglang.kernels.ops.layernorm import mhc as _mhcops
    from sglang.srt.layers import logits_processor as _lp
    _orig_mhc_combine = _mhcops.mhc_combine
    _orig_get_logits = _lp.LogitsProcessor._get_logits

    def _mhc_combine(x_flat, pre, hc_mult, dtype, *args, **kwargs):
        hx = _head_x(x_flat)
        if hx is not None and x_flat.data_ptr() != hx.data_ptr():
            if not _STATE.get("head_seen"):
                _STATE["head_seen"] = True
                _log("the head's input from the last MoE kernel (mhc_combine and the final norm passed)")
            return hx
        return _orig_mhc_combine(x_flat, pre, hc_mult, dtype, *args, **kwargs)

    def _get_logits(self, hidden_states, lm_head, logits_metadata, embedding_bias=None, use_logits_buffer=True):
        S = _head_of(hidden_states)
        hd, hx = (None, None) if S is None else (S.get("head"), _head_x(hidden_states))
        if hd is None or hx is None or hidden_states.data_ptr() != hx.data_ptr():
            return _orig_get_logits(self, hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer)
        assert embedding_bias is None and self.logit_scale is None and not self.final_logit_softcapping, \
            "the LM head in the kernel: no logit scale, bias or softcap"
        out = hd.w["logits"][:hidden_states.shape[0]]   # (computed by the last MoE kernel; n rows of a smaller step)
        if CHECK and not torch.cuda.is_current_stream_capturing() and hd.steps <= CHECK_STEPS:   # SGLang's LM head on the same x
            got = out.clone()
            ref = _orig_get_logits(self, hidden_states, lm_head, logits_metadata, embedding_bias, False).float()
            torch.cuda.synchronize()
            if _rank() == 0:
                am = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
                top2 = ref.topk(2, -1).values
                _log(f"check head step {hd.steps}: logits relRMS static vs SGLang {_relrms(got, ref):.3e}, argmax equal {am:.3f}, "
                     f"SGLang's top-2 gap min {(top2[:, 0] - top2[:, 1]).min().item():.3e}" +
                     (f", the kernel's ids equal torch.argmax of its logits "
                      f"{bool(torch.equal(hd.w['head_ids'].long(), got.argmax(-1)))}" if "head_ids" in hd.w else ""))
            out.copy_(got)
        return out

    _mhcops.mhc_combine = _mhc_combine
    _lp.LogitsProcessor._get_logits = _get_logits
_orig_run_moe_post = _mhc.run_moe_post
_orig_run_attn_post = _mhc.run_attn_post
_orig_read = _bd.HcReadCall.read


def _read(self, residual, norm, quant_format="", post_residual_addition=None):
    """HcReadCall.read: the streams this sublayer starts from, for its static layer: only of a decode step it runs (holding a
    prefill's streams would keep 1.3 GB per sublayer alive)."""
    x, state = _orig_read(self, residual, norm, quant_format, post_residual_addition)
    sub = self.layer.self_attn if self.attention else self.layer.mlp
    st = getattr(sub, "_dsv41", None)
    if st is not None and isinstance(state, _bd.ReadState) and self.batch.forward_mode.is_decode() and \
            _ok_rows(state.streams.shape[0]):
        if _T_of(state.streams.shape[0]) != T:   # (DSV41_STATIC_T)
            st = _pick(sub, state.streams.shape[0])
        st.R = state.streams
    return x, state


def _mhc_end(st, orig, hc, out, residual, stats_stream, next, world_size, precomputed, tag):
    """The end of a sublayer whose kernel ran mHC: its state; in check mode SGLang's post too, the two compared, SGLang's kept."""
    if not CHECK:
        return st.hc_state(next, _mhc)
    state = orig(hc, out, residual, stats_stream=stats_stream, next=next, world_size=world_size, precomputed=precomputed)
    torch.cuda.synchronize()
    if _rank() == 0 and st.steps <= CHECK_STEPS:
        w, rows = st.w, getattr(state.input, "rows", None)
        msg = f"check mHC {tag} L{st.layer} step {st.steps}: R' relRMS {_relrms(w['streams_out'], state.streams.flatten(1)):.2e}, " \
              f"pre {_relrms(w['h_pre'], state.pre):.2e}"
        if "gamma_next" in w and rows is not None:
            msg += f", x {_relrms(w['x_out'], rows):.2e}"
        _log(msg + f" (next {'yes' if next is not None else 'no'})")
    return state if KEEP == "sgl" else st.hc_state(next, _mhc)


def _run_attn_post(hc, out, residual, *, stats_stream, next, world_size, precomputed=None):
    st = _STATE.pop("pending", None)
    if st is None:
        return _orig_run_attn_post(hc, out, residual, stats_stream=stats_stream, next=next, world_size=world_size,
                                   precomputed=precomputed)
    return _mhc_end(st, _orig_run_attn_post, hc, out, residual, stats_stream, next, world_size, precomputed, "attn")


def _run_moe_post(hc, out, residual, *, stats_stream, next, world_size, precomputed=None):
    st = _STATE.pop("pending", None)
    if st is None:
        return _orig_run_moe_post(hc, out, residual, stats_stream=stats_stream, next=next, world_size=world_size,
                                  precomputed=precomputed)
    return _mhc_end(st, _orig_run_moe_post, hc, out, residual, stats_stream, next, world_size, precomputed, "moe")


_mhc.run_moe_post = _run_moe_post
_mhc.run_attn_post = _run_attn_post
_bd.HcReadCall.read = _read
_bd.MoeTransport.prepare_output = _moe_prepare
_mr.ModelRunner.init_cuda_graphs = _init_cuda_graphs
_v4.MQALayer.forward = _attn_forward
_dv2.DeepseekV2MoE.forward = _moe_forward
if HEAD:
    from sglang.srt.environ import envs as _envs3
    from sglang.srt.models.unlimited_ocr_v2_support.greedy_graph import UocrGreedyGraph as _UGG3
    _ha_used = [0, 0]   # (batches from the kernel's ids, batches the sampler ran)

    class _HeadGreedy(_UGG3):
        """The greedy ids of a decode graph's replay from the last MoE kernel (the head's gather: hd.w["head_ids"], int32);
        SGLang's in-graph greedy helper's rules for when they are what the sampler would pick (a replayed decode batch, all
        greedy, no logprobs, nothing that changes the logits), and the logits must be the kernel's own"""
        def __init__(self, **kw):
            super().__init__(**kw)
            self.recorded = False

        def capture_tail_hook(self, runner, out, forward_batch, num_tokens):
            lg = None if out is None else out.next_token_logits
            hd = None if lg is None else _head_by_logits(lg)
            if hd is not None and "head_ids" in hd.w:
                self.recorded = True

        def before_forward(self, forward_batch, *, replays_graph, decode_graph_runner):
            self._replayed_batch = forward_batch if replays_graph else None

        def recorded_ids(self, logits_output, forward_batch, *, watermark_state):
            lg = logits_output.next_token_logits
            hd = None if lg is None else _head_by_logits(lg)
            si = forward_batch.sampling_info
            rows = 0 if lg is None or lg.dim() != 2 else lg.shape[0]   # (DSV41_STATIC_ROWS: a step of fewer rows)
            ok = (self.recorded and hd is not None and lg is not None and lg.dim() == 2 and _ok_rows(rows)
                  and lg.data_ptr() == hd.w["logits"].data_ptr() and forward_batch is self._replayed_batch
                  and forward_batch.forward_mode.is_decode() and si.is_all_greedy and not forward_batch.return_logprob
                  and not (watermark_state is not None and si.has_watermark_candidates)
                  and si.logit_bias is None and si.grammar_mask is None and not si.has_custom_logit_processor
                  and not (si.penalizer_orchestrator is not None and si.penalizer_orchestrator.is_required)
                  and not _envs3.SGLANG_SANITIZE_NAN_LOGITS.get())
            _ha_used[0 if ok else 1] += 1
            if sum(_ha_used) in (1, 16, 256):
                _log(f"head argmax: {_ha_used[0]} batches from the kernel's ids, {_ha_used[1]} by the sampler")
            return hd.w["head_ids"][:rows].clone() if ok else None   # (int32: the sampler's contract; a copy: the next replay
            # rewrites the buffer)

    _orig_init_ugg3 = _mr.ModelRunner.maybe_init_uocr_greedy_graph

    def _maybe_init_ugg3(self):
        _orig_init_ugg3(self)
        if self.uocr_greedy_graph is None:
            self.uocr_greedy_graph = _HeadGreedy(max_bs=max([T] + TS), device=self.device)
            self.capture_tail_hooks.append(self.uocr_greedy_graph.capture_tail_hook)
            _log("head argmax: the decode graphs' replays take the last MoE kernel's greedy ids")
    _mr.ModelRunner.maybe_init_uocr_greedy_graph = _maybe_init_ugg3
print(f"[dsv41_static] patched SGLang: attention {'all' if ATTN is None else sorted(ATTN)}, MoE "
      f"{'all' if MOE is None else sorted(MOE)} ({'check, keep ' + KEEP if CHECK else 'replace'}"
      f"{', the LM head in the kernel' if HEAD else ''})", flush=True)
