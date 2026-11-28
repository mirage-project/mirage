"""Golden references for the DeepSeek-V4.1-Flash attention layer: the cases of demo.py --golden.

The slice is the official Attention.forward (inference/model.py L766-792): x [T, 5120] bf16 and one position per row
-> [T, 5120] bf16. hc_pre, attn_norm and hc_post stay outside it.

A case is one layer and one start position per row, run by the official code (model.py + kernel.py, TileLang) on one
GPU (world_size = 1, all 64 heads). The official decode path takes one start_pos for the whole batch, so every row
runs on its own (batch 1, in fresh Attention modules and a fresh SharedAttentionRuntime, so no state carries over
between rows or cases):
  1. prefill p tokens (start_pos = 0), which fills the caches and the compressor state
  2. `steps` decode steps at p, p + 1, ...: each step runs a traced copy of the decode path, which records the
     intermediates the task bodies produce, then the unmodified official forward from the same state; the output, the
     state and what the layer publishes to the next layers must match bit for bit
The rows are then stacked into T rows.

Layers that read another layer's shared state (Reuse L3 and L21, Reindex L24) run their sources first, in the same
row and the same step (L3 after L2; L21 and L24 after L20), with their own random input. What the slice reads from
them is saved per step as an input: in.compress_kv, in.topk_idxs, in.index_k, in.candidates.

At p = 0 the official forward takes its prefill branch (start_pos == 0): the window list is [0] and the compressed
indices start at offset 1 instead of 128. The traced decode path keeps the decode layout (128 window slots, offset
128) and must give the same state; its output must too, except in r = 1 layers, where the prefill branch has the
window key and the compressed key in one 64-key block of sparse_attn and the decode layout has them in two, which
rounds differently; there the traced step, redone in the prefill layout, must give the official output exactly. y is
the decode path's output; y_official is the official forward's. A source's top-k at p = 0 is moved to offset 128
before it is saved or fed to the traced path.

The caches hold dequantized bf16 values (the official code fake-quantizes in place). Every in-place quantization of
the official forward is also run out of place first, and its bytes and scales are kept in the kernel's layout next to
each cache (<cache>.fp8 / .fp4 and <cache>.scale); they must dequantize to the cache exactly.

Inputs are random: x = RMSNorm(randn) with the layer's attn_norm weight, so x has the scale of the real input.

Output (--out):
  weights_L<l>.safetensors          the layer's weights as the reference used them, and freqs_cis
  L<l>_<case>/case.json             layer, variant, steps, state and tensor names, per-row positions
  L<l>_<case>/shared.safetensors    the state before the first step
  L<l>_<case>/step<k>.safetensors   step k: inputs (x, positions, in.*), y, intermediates, the state after the step

Run on one idle GPU, with the official inference code's requirements (the checkpoint's inference/requirements.txt):
    python golden_dump.py --checkpoint DIR --out GOLDEN_DIR
"""
import argparse
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--checkpoint", required=True)
CKPT = _ap.parse_known_args()[0].checkpoint   # the checkpoint: its inference/ code (imported here) and its shards
sys.path.insert(0, os.path.join(CKPT, "inference"))
import model as ref  # noqa: E402  the official inference/model.py
from kernel import act_quant, fp4_act_quant, sparse_attn  # noqa: E402
from model import Attention, ModelArgs, RMSNorm, apply_rotary_emb, select_candidate_blocks  # noqa: E402

FP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]   # e2m1 magnitudes; bit 3 is the sign
E4M3, E8M0, FP4 = torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.float4_e2m1fn_x2
# the kernel layout of each quantized cache: (bytes dtype, values per byte, values per scale, scale dtype)
CACHE_FORMATS = {"window_kv_cache": ("fp8", E4M3, 1, 32, E8M0), "compress_kv_cache": ("fp4", FP4, 2, 16, E4M3),
                 "indexer.k_cache": ("fp4", FP4, 2, 32, E8M0)}


def make_args(max_seq_len: int) -> ModelArgs:
    """ModelArgs from inference/config.json (batch 1), and the module globals model.Transformer.__init__ sets."""
    with open(os.path.join(CKPT, "inference", "config.json")) as f:
        args = ModelArgs(**json.load(f))
    args.max_batch_size, args.max_seq_len = 1, max_seq_len
    ref.world_size, ref.rank = 1, 0
    ref.default_dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
    return args


def sources_of(layer: int, args: ModelArgs) -> list:
    """The earlier layers whose shared state this layer reads (and theirs, recursively), in layer order."""
    out = set()
    if args.compress_ratios[layer]:
        out.add(max(s for s in args.kv_source_layers if s <= layer))
        out.add(max(s for s in args.index_source_layers if s <= layer))
        if layer in args.index_source_layers and 0 <= args.candidate_source_layer < layer:
            out.add(args.candidate_source_layer)
    out.discard(layer)
    for s in list(out):
        out.update(sources_of(s, args))
    return sorted(out)


def kv_source_of(layer: int, args: ModelArgs) -> int:
    return max(s for s in args.kv_source_layers if s <= layer)


def variant_of(a: Attention) -> str:
    if not a.compress_ratio:
        return "swa"
    if a.is_kv_source:
        return f"full_r{a.compress_ratio}"
    return "reindex" if a.is_index_source else "reuse"


def load_layer_weights(layer: int) -> tuple:
    """This layer's Attention tensors from the checkpoint (named as Attention's parameters) and its attn_norm weight."""
    prefix = f"layers.{layer}."
    with open(os.path.join(CKPT, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    shards = sorted({v for k, v in weight_map.items() if k.startswith(prefix + "attn")})
    sd, norm_w = {}, None
    for shard in shards:
        with safe_open(os.path.join(CKPT, shard), framework="pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith(prefix + "attn."):
                    sd[name[len(prefix + "attn."):]] = f.get_tensor(name)
                elif name == prefix + "attn_norm.weight":
                    norm_w = f.get_tensor(name)
    # convert.py: wo_a is dequantized from FP8 (32 x 32 block scales) to bf16
    w, s = sd["wo_a.weight"], sd.pop("wo_a.scale")
    extra = {"wo_a.weight_fp8": w, "wo_a.scale": s}
    bo, bi = w.size(0) // s.size(0), w.size(1) // s.size(1)
    w = w.unflatten(0, (-1, bo)).unflatten(-1, (-1, bi)).float() * s[:, None, :, None].float()
    sd["wo_a.weight"] = w.flatten(2, 3).flatten(0, 1).bfloat16()
    return sd, extra, norm_w


def state_buffers(a: Attention) -> dict:
    """The layer's own per-request state (window cache; compressed KV, compressor state and index K for sources)."""
    out = {"window_kv_cache": a.window_kv_cache}
    if a.is_kv_source:
        out["compress_kv_cache"] = a.compress_kv_cache
        if a.compress_ratio > 1:
            out["compressor.kv_state"] = a.compressor.kv_state
            out["compressor.score_state"] = a.compressor.score_state
    if a.indexer is not None and a.indexer.owns_k:
        out["indexer.k_cache"] = a.indexer.k_cache
    return out


def snapshot(a: Attention) -> dict:
    return {k: v.clone() for k, v in state_buffers(a).items()}


def restore(a: Attention, snap: dict) -> None:
    for k, v in state_buffers(a).items():
        v.copy_(snap[k])


def n_entries(a: Attention, last_pos: int) -> int:
    """Compressed entries the steps up to `last_pos` can touch (at least 1, so no tensor is empty)."""
    return max(1, (last_pos + 1) // a.compress_ratio)


def trim(snap: dict, a: Attention, last_pos: int) -> dict:
    """Keep the compressed cache rows the steps up to `last_pos` can touch; the window cache stays whole."""
    n = n_entries(a, last_pos) if a.compress_ratio else 0
    return {k: (v[:, :n] if k.startswith(("compress_kv_cache", "indexer.k_cache")) else v) for k, v in snap.items()}


# ---- the caches in the kernel's layout ----

class QuantLog:
    """While active, every in-place (fake) quantization model.py does also runs out of place first, and its bytes and
    scales are kept: the caches hold only the dequantized values."""

    def __enter__(self):
        self.fp8, self.fp4 = [], []
        aq, fq = self.saved = ref.act_quant, ref.fp4_act_quant

        def act_quant_logged(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
            if inplace:
                self.fp8.append(aq(x, block_size, scale_fmt, scale_dtype))
            return aq(x, block_size, scale_fmt, scale_dtype, inplace)

        def fp4_act_quant_logged(x, block_size=32, inplace=False, scale_dtype=E8M0):
            if inplace:
                self.fp4.append(fq(x, block_size, False, scale_dtype))
            return fq(x, block_size, inplace, scale_dtype)

        ref.act_quant, ref.fp4_act_quant = act_quant_logged, fp4_act_quant_logged
        return self

    def __exit__(self, *exc):
        ref.act_quant, ref.fp4_act_quant = self.saved

    def window(self, a: Attention) -> tuple:
        (out,) = [v for v in self.fp8 if v[0].dim() == 3 and v[0].size(-1) == a.head_dim]
        return out

    def compressed(self) -> list:
        return [v for v in self.fp4 if v[1].dtype == E4M3]

    def index_k(self) -> list:
        return [v for v in self.fp4 if v[1].dtype == E8M0 and v[0].dim() == 3]


def new_mirror(a: Attention) -> dict:
    """Bytes and scales of each quantized cache of `a`, as uint8, zero where nothing is written."""
    out = {}
    for name, buf in state_buffers(a).items():
        if name in CACHE_FORMATS:
            kind, _, per_byte, block, _ = CACHE_FORMATS[name]
            b, n, d = buf.shape
            out[f"{name}.{kind}"] = torch.zeros(b, n, d // per_byte, dtype=torch.uint8)
            out[f"{name}.scale"] = torch.zeros(b, n, d // block, dtype=torch.uint8)
    return out


def u8(v: torch.Tensor) -> torch.Tensor:
    return v.view(torch.uint8)


def apply_log(a: Attention, mirror: dict, log: QuantLog, start_pos: int, seqlen: int) -> None:
    """Write the logged bytes where the official forward wrote the values (Attention._window_kv, _compress_kv,
    Indexer.forward)."""
    win = a.window_size
    q, s = log.window(a)
    for key, v in (("window_kv_cache.fp8", q), ("window_kv_cache.scale", s)):
        m, v = mirror[key], u8(v)
        if start_pos == 0:
            if seqlen <= win:
                m[:, :seqlen] = v
            else:
                cutoff = seqlen % win
                m[:, cutoff:win], m[:, :cutoff] = v[:, -win:].split([win - cutoff, cutoff], dim=1)
        else:
            m[:, start_pos % win] = v[:, 0]
    for name, entries in (("compress_kv_cache", log.compressed()), ("indexer.k_cache", log.index_k())):
        if f"{name}.scale" not in mirror:
            assert not entries, f"L{a.layer_id}: {name} quantized but not owned"
            continue
        assert len(entries) <= 1
        for q, s in entries:
            i = start_pos // a.compress_ratio
            mirror[f"{name}.fp4"][:, i:i + q.size(1)] = u8(q)
            mirror[f"{name}.scale"][:, i:i + q.size(1)] = u8(s)


def mirror_tensors(mirror: dict) -> dict:
    """The mirror with each tensor viewed as its real dtype, cloned."""
    out = {}
    for key, v in mirror.items():
        name, part = key.rsplit(".", 1)
        _, dtype, _, _, scale_dtype = CACHE_FORMATS[name]
        out[key] = v.clone().view(scale_dtype if part == "scale" else dtype)
    return out


def check_mirror(a: Attention, mirror: dict, where: str) -> None:
    """The bytes and scales dequantize to exactly the values in each cache."""
    st = state_buffers(a)
    for name, (kind, dtype, _, block, scale_dtype) in CACHE_FORMATS.items():
        if name in st:
            got = dequant(mirror[f"{name}.{kind}"].view(dtype), mirror[f"{name}.scale"].view(scale_dtype), block)
            assert torch.equal(got, st[name]), f"{where}: {name} bytes do not dequantize to the cache"


# ---- the traced decode path ----

def window_idxs(win: int, bsz: int, start_pos: int) -> torch.Tensor:
    """get_window_topk_idxs' decode list, also at start_pos 0 (slots oldest first, -1 where nothing is written)."""
    oldest = start_pos % win + 1
    idxs = torch.cat([torch.arange(oldest, win), torch.arange(oldest)])
    idxs = torch.where(idxs > start_pos, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def compressor_traced(c, x, start_pos, t):
    """model.Compressor.forward, decode branch: the latent before RoPE, or None while the group is incomplete."""
    bsz, ratio = x.size(0), c.compress_ratio
    if ratio == 1:
        kv = c.wkv(x)
        t["cmp.wkv"] = kv.clone()
        latent = c.norm(kv)
    else:
        dtype = x.dtype
        x = x.float()
        kv, score = c.wkv(x), c.wgate(x)
        t["cmp.wkv"], t["cmp.wgate"] = kv.clone(), score.clone()
        slot = start_pos % ratio
        c.kv_state[:bsz, slot] = kv.squeeze(1)
        c.score_state[:bsz, slot] = score.squeeze(1)
        if (start_pos + 1) % ratio:
            return None
        kv = (c.kv_state[:bsz] * c.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)
        t["cmp.pooled"] = kv.clone()
        latent = c.norm(kv.to(dtype))
    t["latent"] = latent.clone()
    return latent


def indexer_traced(ix, x, qr, latent, start_pos, offset, t):
    """model.Indexer.forward, decode branch, recording its intermediates."""
    sh = ref.shared_attn
    bsz = x.size(0)
    ratio, rd, end_pos = ix.compress_ratio, ix.rope_head_dim, start_pos + 1
    if ix.owns_k and latent is not None:
        k = ix.wk(latent)
        t["idx.wk"] = k.clone()
        k = ix.k_norm(k)
        apply_rotary_emb(k[..., -rd:], ix.freqs_cis[start_pos + 1 - ratio].unsqueeze(0))
        t["idx.k_unquant"] = k.clone()
        t["idx.k_fp4"], t["idx.k_scale"] = fp4_act_quant(k, ref.fp4_block_size)
        fp4_act_quant(k, ref.fp4_block_size, True)
        t["idx.k"] = k
        ix.k_cache[:bsz, start_pos // ratio] = k.squeeze(1)
    if ix.owns_k:
        sh.index_k = ix.k_cache
    q = ix.wq_b(qr).unflatten(-1, (ix.n_local_heads, ix.index_head_dim))
    t["idx.wq_b"] = q.clone()
    apply_rotary_emb(q[..., -rd:], ix.freqs_cis[start_pos:end_pos])
    t["idx.q_unquant"] = q.clone()
    t["idx.q_fp4"], t["idx.q_scale"] = fp4_act_quant(q, ref.fp4_block_size)
    fp4_act_quant(q, ref.fp4_block_size, True)
    t["idx.q"] = q
    index_k = sh.index_k[:bsz, :end_pos // ratio]
    w = ix.weights_proj(x)
    t["idx.weights_proj"] = w.clone()
    w = w * (ix.softmax_scale * ix.n_heads ** -0.5)
    t["idx.w"] = w
    score = torch.einsum("bshd,btd->bsht", q, index_k)
    score = (score.relu_() * w.unsqueeze(-1)).sum(dim=2)
    t["idx.score"] = score
    compress_lens = end_pos // ratio
    if ix.is_candidate_source:
        sh.candidates = select_candidate_blocks(score, compress_lens, ix.candidate_topk_blocks,
                                                ix.candidate_block_size)
        t["idx.candidates"] = sh.candidates
    elif ix.uses_candidates:
        score = score.masked_fill(~sh.candidates, -torch.inf)
        t["idx.score_masked"] = score
    topk = min(ix.index_topk, end_pos // ratio)
    idxs = score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    idxs = torch.where(idxs < compress_lens, idxs + offset, -1).int()
    t["idx.topk"] = idxs
    return idxs


def attn_traced(a, x, start_pos, t, shared_topk):
    """model.Attention.forward, decode branch, recording its intermediates. `shared_topk` is the index source's
    top-k in the decode layout, for a layer that is not one."""
    sh = ref.shared_attn
    bsz = x.size(0)
    freqs_cis = a.freqs_cis[start_pos:start_pos + 1]
    win, ratio, rd = a.window_size, a.compress_ratio, a.rope_head_dim
    blk, fmt, sdt = ref.fp8_block_size, ref.scale_fmt, ref.scale_dtype
    # act_quant: what linear() does to x inside wq_a and wkv
    t["x_q"], t["x_s"] = act_quant(x, blk, fmt, sdt)
    # q
    qr = a.wq_a(x)
    t["wq_a"] = qr.clone()
    qr = a.q_norm(qr)
    t["qr"] = qr
    t["qr_q"], t["qr_s"] = act_quant(qr, blk, fmt, sdt)
    q = a.wq_b(qr).unflatten(-1, (a.n_local_heads, a.head_dim))
    t["wq_b"] = q.clone()
    apply_rotary_emb(q[..., -rd:], freqs_cis)
    t["q"] = q
    # window kv
    kv = a.wkv(x)
    t["wkv"] = kv.clone()
    kv = a.kv_norm(kv)
    apply_rotary_emb(kv[..., -rd:], freqs_cis)
    t["kv_unquant"] = kv.clone()
    t["kv_q"], t["kv_s"] = act_quant(kv, blk, fmt, sdt)
    act_quant(kv, blk, fmt, sdt, True)
    t["kv"] = kv
    a.window_kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
    kv = a.window_kv_cache[:bsz]
    topk_idxs = window_idxs(win, bsz, start_pos)
    # compressed kv and its top-k
    if ratio:
        offset, compress_len, latent = win, (start_pos + 1) // ratio, None
        if a.is_kv_source:
            latent = compressor_traced(a.compressor, x, start_pos, t)
            sh.compress_kv = a.compress_kv_cache
        if not a.is_index_source:
            idxs = shared_topk
        else:
            if compress_len == 0:
                idxs = torch.empty(bsz, 1, 0, dtype=torch.int32)
            else:
                if a.indexer.freqs_cis is None:
                    a.indexer.freqs_cis = a.freqs_cis
                idxs = indexer_traced(a.indexer, x, qr, latent, start_pos, offset, t)
            sh.topk_idxs = idxs
        if latent is not None:
            apply_rotary_emb(latent[..., -rd:], a.freqs_cis[start_pos + 1 - ratio].unsqueeze(0))
            t["ckv_unquant"] = latent.clone()
            t["ckv_fp4"], t["ckv_scale"] = fp4_act_quant(latent, 16, scale_dtype=E4M3)
            fp4_act_quant(latent, 16, True, scale_dtype=E4M3)
            t["ckv"] = latent
            a.compress_kv_cache[:bsz, start_pos // ratio] = latent.squeeze(1)
        kv = torch.cat([kv, sh.compress_kv[:bsz, :compress_len]], dim=1)
        topk_idxs = torch.cat([topk_idxs, idxs], dim=-1)
    t["topk_idxs"] = topk_idxs
    # attention
    o = sparse_attn(q, kv, a.attn_sink, topk_idxs, a.softmax_scale)
    t["o_attn"] = o.clone()
    apply_rotary_emb(o[..., -rd:], freqs_cis, True)
    t["o"] = o.clone()
    # o projections
    o = o.view(bsz, 1, a.n_local_groups, -1)
    t["o_q"], t["o_s"] = act_quant(o, blk, fmt, sdt)
    act_quant(o, blk, fmt, sdt, True)
    t["o_fq"] = o.clone()
    wo_a = a.wo_a.weight.view(a.n_local_groups, a.o_lora_rank, -1)
    o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
    t["wo_a"] = o
    t["wo_a_q"], t["wo_a_s"] = act_quant(o.flatten(2), blk, fmt, sdt)
    return a.wo_b(o.flatten(2))


def attn_out(a, o, start_pos):
    """Attention.forward after sparse_attn: inverse RoPE, o fake-quantized, wo_a (grouped), wo_b."""
    bsz = o.size(0)
    apply_rotary_emb(o[..., -a.rope_head_dim:], a.freqs_cis[start_pos:start_pos + 1], True)
    o = o.view(bsz, 1, a.n_local_groups, -1)
    act_quant(o, ref.fp8_block_size, ref.scale_fmt, ref.scale_dtype, True)
    wo_a = a.wo_a.weight.view(a.n_local_groups, a.o_lora_rank, -1)
    return a.wo_b(torch.einsum("bsgd,grd->bsgr", o, wo_a).flatten(2))


def prefill_layout_out(a, t, start_pos):
    """The traced step's attention redone in the prefill branch's layout (start_pos 0): this token's key, then the
    compressed entries at offset 1. Run after the official forward, which wrote the compressed cache."""
    win = a.window_size
    compress_len = (start_pos + 1) // a.compress_ratio
    kv = torch.cat([t["kv"], ref.shared_attn.compress_kv[:, :compress_len]], dim=1)
    idxs = t["topk_idxs"][..., win:]
    idxs = torch.cat([torch.zeros_like(idxs[..., :1]), torch.where(idxs >= 0, idxs - win + 1, -1)], dim=-1)
    return attn_out(a, sparse_attn(t["q"], kv, a.attn_sink, idxs, a.softmax_scale), start_pos)


# ---- checks and stacking ----

def fp4_to_float(packed: torch.Tensor) -> torch.Tensor:
    """float4_e2m1fn_x2 [..., n / 2] -> float [..., n]; element 2i in the low nibble, 2i + 1 in the high one."""
    b = packed.view(torch.uint8)
    nib = torch.stack([b & 0xF, b >> 4], dim=-1).flatten(-2).long()
    lut = torch.tensor(FP4_VALUES + [-v for v in FP4_VALUES], device=b.device)
    return lut[nib]


def dequant(q: torch.Tensor, s: torch.Tensor, block: int) -> torch.Tensor:
    v = fp4_to_float(q) if q.dtype == FP4 else q.float()
    return (v.unflatten(-1, (-1, block)) * s.float().unsqueeze(-1)).flatten(-2).bfloat16()


def same(x: torch.Tensor, y: torch.Tensor) -> bool:
    if x.dtype != y.dtype or x.shape != y.shape:
        return False
    if x.element_size() == 1 and x.dtype not in (torch.bool, torch.int8, torch.uint8):
        x, y = u8(x), u8(y)
    return torch.equal(x, y)


def check_quant(t: dict, where: str) -> None:
    """The saved bytes and scales dequantize to exactly the values the reference continued with."""
    pairs = [("kv_q", "kv_s", 32, "kv"), ("ckv_fp4", "ckv_scale", 16, "ckv"), ("idx.k_fp4", "idx.k_scale", 32, "idx.k"),
             ("idx.q_fp4", "idx.q_scale", 32, "idx.q"), ("o_q", "o_s", 32, "o_fq")]
    for qn, sn, block, target in pairs:
        if qn in t:
            assert torch.equal(dequant(t[qn], t[sn], block), t[target]), f"{where}: {qn} x {sn} != {target}"


def to_decode_layout(idxs: torch.Tensor, start_pos: int, win: int) -> torch.Tensor:
    """A compressed top-k from the official forward in the decode layout: at start_pos 0 the prefill branch puts the
    compressed entries after the 1 key of the chunk, in decode they follow the 128 window slots."""
    return torch.where(idxs >= 0, idxs - 1 + win, idxs) if start_pos == 0 else idxs


def squeeze_seq(d: dict) -> dict:
    """Drop the length-1 sequence dimension the reference keeps at decode ([1, 1, ...] -> [1, ...])."""
    return {k: (v.squeeze(1) if v.dim() >= 2 and v.size(1) == 1 else v) for k, v in d.items()}


def zeros_as(v: torch.Tensor) -> torch.Tensor:
    if v.element_size() == 1 and v.dtype not in (torch.bool, torch.int8, torch.uint8):
        return torch.zeros(v.shape, dtype=torch.uint8, device=v.device).view(v.dtype)   # fp8 / fp4 / e8m0
    return torch.zeros_like(v)


def stack_rows(rows: list) -> dict:
    """Stack per-row tensors [1, ...] into [T, ...]. Index lists, scores and masks have a length that depends on the
    position: they are padded at the end (indices with -1, scores with -inf, masks with False). A tensor a row did not
    produce (the compressor did not fire) is zero for that row."""
    out = {}
    for name in sorted(set().union(*rows)):
        vals = [r.get(name) for r in rows]
        first = next(v for v in vals if v is not None)
        n = max(v.shape[-1] for v in vals if v is not None)
        parts = []
        for v in vals:
            v = zeros_as(first) if v is None else v
            if v.shape[-1] < n:
                fill = False if v.dtype == torch.bool else float("-inf") if v.is_floating_point() else -1
                v = torch.cat([v, v.new_full((*v.shape[:-1], n - v.shape[-1]), fill)], dim=-1)
            parts.append(v)
        out[name] = torch.cat(parts)
    return out


def norm_input(norm: RMSNorm, gen: torch.Generator, n: int) -> torch.Tensor:
    return norm(torch.randn((1, n, norm.dim), generator=gen, device="cuda").bfloat16())


# ---- cases ----

class Ctx:
    """What every row needs: args, and per layer its weights (on the GPU), attn_norm and sources."""

    def __init__(self, args: ModelArgs, layers: list):
        self.args = args
        need = sorted(set(layers).union(*(sources_of(l, args) for l in layers)))
        self.sd, self.extra, self.norm, self.sources = {}, {}, {}, {}
        for l in need:
            sd, extra, norm_w = load_layer_weights(l)
            self.sd[l] = {k: v.cuda() for k, v in sd.items()}
            self.extra[l] = extra
            with torch.device("cuda"):
                self.norm[l] = RMSNorm(args.dim, args.norm_eps)
            self.norm[l].weight.data.copy_(norm_w)
            self.sources[l] = sources_of(l, args)


def shared_inputs(a: Attention, mirrors: dict, args: ModelArgs, last: int, start_pos: int) -> tuple:
    """What the layer reads from its sources this step (saved as in.*), and the source's top-k in the decode layout."""
    sh, out, topk = ref.shared_attn, {}, None
    if not a.compress_ratio:
        return out, topk
    n, src = n_entries(a, last), mirrors[kv_source_of(a.layer_id, args)]
    if not a.is_kv_source:
        out["in.compress_kv"] = sh.compress_kv[:, :n].clone()
        out.update({k.replace("compress_kv_cache", "in.compress_kv"): v[:, :n]
                    for k, v in mirror_tensors(src).items() if k.startswith("compress_kv_cache.")})
    if not a.is_index_source:
        topk = to_decode_layout(sh.topk_idxs, start_pos, a.window_size)
        out["in.topk_idxs"] = topk.squeeze(1)
    elif not a.indexer.owns_k:
        out["in.index_k"] = sh.index_k[:, :n].clone()
        out.update({k.replace("indexer.k_cache", "in.index_k"): v[:, :n]
                    for k, v in mirror_tensors(src).items() if k.startswith("indexer.k_cache.")})
        if a.indexer.uses_candidates:
            out["in.candidates"] = sh.candidates.squeeze(1).clone()
    return out, topk


@torch.inference_mode()
def run_row(layer: int, pos: int, steps: int, last: int, ctx: Ctx, gen: torch.Generator):
    """One row: fresh modules for the layer and its sources, prefill `pos` tokens, then `steps` traced and checked decode
    steps. The saved state keeps the compressed cache rows up to the case's last position `last`, the same for every
    row. Returns (state before step 0, per-step tensors, the layer's module, per-step notes)."""
    args = ctx.args
    ref.shared_attn = ref.SharedAttentionRuntime()
    order = ctx.sources[layer] + [layer]
    mods, mirrors = {}, {}
    for l in order:
        with torch.device("cuda"):
            mods[l] = Attention(l, args)
        mods[l].load_state_dict(ctx.sd[l], strict=True)
        mods[l].eval()
        mirrors[l] = new_mirror(mods[l])
    a = mods[layer]

    def official(l, x, p):
        with QuantLog() as log:
            y = mods[l](x, p)
        apply_log(mods[l], mirrors[l], log, p, x.size(1))
        check_mirror(mods[l], mirrors[l], f"L{l} p{p} (row of L{layer})")
        return y, log

    if pos > 0:
        for l in order:
            official(l, norm_input(ctx.norm[l], gen, pos), 0)
    state0 = trim({**snapshot(a), **mirror_tensors(mirrors[layer])}, a, last)
    out, notes = [], []
    for k in range(steps):
        p = pos + k
        where = f"L{layer} p{p}"
        for l in order[:-1]:
            official(l, norm_input(ctx.norm[l], gen, 1), p)
        shared_in, shared_topk = shared_inputs(a, mirrors, args, last, p)
        x = norm_input(ctx.norm[layer], gen, 1)
        before, sh_before = snapshot(a), dict(vars(ref.shared_attn))
        t = {}
        y_traced = attn_traced(a, x.clone(), p, t, shared_topk)
        after_traced = snapshot(a)
        published = (ref.shared_attn.topk_idxs, ref.shared_attn.candidates)
        restore(a, before)
        vars(ref.shared_attn).update(sh_before)
        y, log = official(layer, x.clone(), p)   # the unmodified official forward
        after = snapshot(a)
        # the traced decode path vs the official forward
        for name in after:
            assert torch.equal(after_traced[name], after[name]), f"{where}: traced state {name} differs"
        if a.is_index_source:
            got = to_decode_layout(ref.shared_attn.topk_idxs, p, a.window_size)
            assert same(published[0], got), f"{where}: traced top-k differs"
        if a.indexer is not None and a.indexer.is_candidate_source:
            assert same(published[1], ref.shared_attn.candidates), f"{where}: traced candidates differ"
        if torch.equal(y_traced, y):
            notes.append(None)
        else:
            # only the prefill branch's layout may differ: redone in it, the traced step gives the official output
            rel = ((y_traced.float() - y.float()).norm() / y.float().norm()).item()
            assert p == 0, f"{where}: traced output differs ({rel:.2e})"
            assert torch.equal(prefill_layout_out(a, t, p), y), f"{where}: traced output differs ({rel:.2e}), also " \
                                                                 "in the prefill layout"
            notes.append(rel)
        # the bytes the traced path saved are the ones the official forward quantized
        check_quant(t, where)
        q, s = log.window(a)
        assert same(q, t["kv_q"]) and same(s, t["kv_s"]), f"{where}: window bytes differ"
        for (qn, sn), entries in ((("ckv_fp4", "ckv_scale"), log.compressed()),
                                  (("idx.k_fp4", "idx.k_scale"), log.index_k())):
            assert len(entries) == (qn in t), f"{where}: {qn} written {len(entries)} times"
            for q, s in entries:
                assert same(q, t[qn]) and same(s, t[sn]), f"{where}: {qn} bytes differ"
        step = squeeze_seq(t)
        step.update({"x": x.squeeze(1), "positions": torch.tensor([p], dtype=torch.int32),
                     "y": y_traced.squeeze(1), "y_official": y.squeeze(1)})
        step.update(shared_in)
        step.update({f"state_after.{n}": v
                     for n, v in trim({**after, **mirror_tensors(mirrors[layer])}, a, last).items()})
        out.append(step)
    return state0, out, a, notes


def to_cpu(d: dict) -> dict:
    return {k: v.detach().contiguous().cpu() for k, v in d.items()}


def describe(d: dict) -> dict:
    return {k: [list(v.shape), str(v.dtype).replace("torch.", "")] for k, v in d.items()}


def write_case(out_dir: str, layer: int, name: str, positions: list, steps: int, ctx: Ctx, seed: int) -> None:
    rows_state, rows_steps, rows_notes = [], [], []
    last = max(positions) + steps - 1
    for r, pos in enumerate(positions):
        gen = torch.Generator(device="cuda").manual_seed(((seed * 1009 + layer) * 100003 + pos) * 31 + r)
        state0, steps_r, a, notes = run_row(layer, pos, steps, last, ctx, gen)
        rows_state.append(state0)
        rows_steps.append(steps_r)
        rows_notes.append(notes)
    case_dir = os.path.join(out_dir, f"L{layer}_{name}")
    os.makedirs(case_dir, exist_ok=True)
    shared = to_cpu(stack_rows(rows_state))
    save_file(shared, os.path.join(case_dir, "shared.safetensors"))
    tensors, fires, y_diff = [], [], []
    for k in range(steps):
        step = to_cpu(stack_rows([rows_steps[r][k] for r in range(len(positions))]))
        save_file(step, os.path.join(case_dir, f"step{k}.safetensors"))
        tensors.append(describe(step))
        r = a.compress_ratio
        fires.append([bool(r) and (p + k + 1) % r == 0 for p in positions])
        y_diff.append([rows_notes[i][k] for i in range(len(positions))])
    args = ctx.args
    inputs = ["x", "positions"] + sorted(n for n in tensors[0] if n.startswith("in."))
    case = {
        "layer": "dsv4_1_attn",
        "ranks": 1,
        "steps": steps,
        "state": sorted(shared),
        "inputs": inputs,
        "outputs": {"y": {"dtype": "bf16", "shape": [len(positions), args.dim]}},
        "meta": {
            "layer_id": layer, "variant": variant_of(a), "sources": ctx.sources[layer],
            "compress_ratio": a.compress_ratio, "window_size": a.window_size, "kv_source": a.is_kv_source,
            "index_source": a.is_index_source, "candidate_source": a.indexer is not None and a.indexer.is_candidate_source,
            "uses_candidates": a.indexer is not None and a.indexer.uses_candidates,
            "index_topk": args.index_topk, "candidate_topk_blocks": args.candidate_topk_blocks,
            "candidate_block_size": args.candidate_block_size, "start_positions": positions,
            "compression_fires": fires, "y_vs_official": y_diff,
            "weights": f"../weights_L{layer}.safetensors", "max_seq_len": args.max_seq_len, "seed": seed,
            "input": "x = RMSNorm(randn) with the layer's attn_norm weight (input_norm.weight in the weights file); "
                     "the sources get their own random input",
            "y": "the decode path's output; y_official is the official forward's (its prefill branch at p = 0). "
                 "y_vs_official: null where they are equal, else the relative RMS of the difference (p = 0, r = 1: "
                 "the prefill branch has the window key and the compressed key in one 64-key block of sparse_attn; "
                 "the traced step redone in that layout gives y_official exactly)",
            "topk_idxs": "decode layout: 128 window slots (oldest first, -1 where not written), then the compressed "
                         "entries at offset 128 (-1 beyond reach)",
            "caches": "<cache> holds the dequantized bf16 values the reference keeps; <cache>.fp8 / .fp4 and "
                      "<cache>.scale are the same values as bytes and scales: window E4M3 per value + E8M0 per 32, "
                      "compressed KV E2M1 + E4M3 per 16, index K E2M1 + E8M0 per 32. Compressed caches keep the "
                      "entries up to the case's last position (at least 1)",
            "in": "in.* are what the layer reads from its sources' launches this step: the compressed KV and its "
                  "bytes, the top-k, L20's index K and candidate mask",
            "padding": "index lists padded with -1, index scores with -inf, masks with False; tensors of a row whose "
                       "compressor did not fire (latent, ckv*, idx.k*, cmp.pooled) are zero",
            "fp4": "float4_e2m1fn_x2: element 2i in the low nibble, 2i + 1 in the high nibble",
            "state_shared": "state before step 0; state_after.<name> in step<k> is the state after step k",
        },
        "tensors": {"shared": describe(shared), "steps": tensors},
    }
    with open(os.path.join(case_dir, "case.json"), "w") as f:
        json.dump(case, f, indent=1)
    diff = [d for s in y_diff for d in s if d is not None]
    print(f"L{layer}_{name}: {variant_of(a)}, positions {positions}, steps {steps}, "
          f"{[len(t) for t in tensors]} tensors per step"
          + (f", y vs official rel {max(diff):.1e} on {len(diff)} rows" if diff else ""), flush=True)


def write_weights(out_dir: str, layer: int, ctx: Ctx) -> None:
    with torch.device("cuda"):
        a = Attention(layer, ctx.args)
    w = dict(ctx.sd[layer])
    w.update(ctx.extra[layer])
    w["input_norm.weight"] = ctx.norm[layer].weight.data
    w["freqs_cis"] = torch.view_as_real(a.freqs_cis)   # [max_seq_len, 32, 2]: cos, sin of each pair's angle
    save_file(to_cpu(w), os.path.join(out_dir, f"weights_L{layer}.safetensors"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="the DeepSeek-V4.1-Flash checkpoint (with its inference/ directory)")
    p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 2, 3, 20, 21, 24])
    p.add_argument("--positions", type=int, nargs="*",
                   default=[0, 1, 2, 3, 4, 5, 126, 127, 128, 129, 1023, 1024, 1025, 1026, 2047, 2048, 4096],
                   help="one case per position: all rows start there, one step")
    p.add_argument("--long-positions", type=int, nargs="*", default=[16383, 16384, 20000],
                   help="more cases for the candidate source's group (kv source L20): candidate pruning starts "
                        "above 2048 x 8 = 16384 compressed entries")
    p.add_argument("--mixed", type=int, nargs="*", default=[0, 1, 3, 5, 125, 127, 1022, 2046],
                   help="one case with a different start position per row; empty: no mixed case")
    p.add_argument("--mixed-long", type=int, nargs="*", default=[0, 3, 127, 510, 1022, 2046, 4095, 16382],
                   help="the mixed case's start positions in the candidate source's group")
    p.add_argument("--mixed-steps", type=int, default=4)
    p.add_argument("--rows", type=int, default=8, help="T: rows per case")
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--seed", type=int, default=0)
    cli = p.parse_args()
    for m in (cli.mixed, cli.mixed_long):
        assert not m or len(m) == cli.rows
    assert max(cli.positions + cli.long_positions + [m + cli.mixed_steps - 1 for m in cli.mixed + cli.mixed_long]) \
        < cli.max_seq_len
    os.makedirs(cli.out, exist_ok=True)

    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    args = make_args(cli.max_seq_len)
    ctx = Ctx(args, cli.layers)
    for layer in cli.layers:
        long = bool(args.compress_ratios[layer]) and kv_source_of(layer, args) == args.candidate_source_layer
        write_weights(cli.out, layer, ctx)
        for pos in cli.positions + (cli.long_positions if long else []):
            write_case(cli.out, layer, f"p{pos}", [pos] * cli.rows, 1, ctx, cli.seed)
        mixed = cli.mixed_long if long else cli.mixed
        if mixed:
            write_case(cli.out, layer, "mixed", mixed, cli.mixed_steps, ctx, cli.seed)
    print("done:", cli.out)


if __name__ == "__main__":
    main()
