"""DeepSeek-V4.1's mHC in the static layers (StaticMegakernel.mhc_nodes), on 4 GPUs, against the official formulas in fp32
on the CPU: first the plain layer on random inputs gives y; then the same layer with the mHC nodes, on the same inputs and random
streams: pre, post, comb, R' and x (the next sublayer's input) relRMS, and the same bits on every GPU. --head (the last MoE
layer): the LM head's logits in the kernel against its own x times head.weight; --engram (MoE, --no-norm): the next layer's
Engram gate on random weights and kv rows (as the attention kernel before leaves them): R'' against the official formulas, and
again over new streams (a missing wait shows as a stale result). --copy-t T: the layers of T built as the SGLang hook builds
them (dsv41_static_layer.layer_module: the demos' copies of that T).

python mhc_check.py --layer 3 --kind attn|moe [--no-norm] [--head | --engram] [--copy-t T] --checkpoint DIR --out DIR
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deepseek_v4_1_csa2 import demo as attn_demo       # noqa: E402
from deepseek_v4_1_csa2 import weights as attn_weights  # noqa: E402
from deepseek_v4_1_moe import demo as moe_demo         # noqa: E402
from deepseek_v4_1_moe import weights as moe_weights   # noqa: E402
from mirage.mpk.static_harness import Harness          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--layer", type=int, default=3)
ap.add_argument("--kind", choices=("attn", "moe"), default="attn")
ap.add_argument("--no-norm", action="store_true", help="the post only")
ap.add_argument("--out", default="build/dsv41_mhc_check")
ap.add_argument("--flag", action="append", default=[], help="an nvcc flag of both builds")
ap.add_argument("--gpus", type=int, default=4, help="the GPUs = the TP size (2: a local run on two GPUs)")
ap.add_argument("--engram", action="store_true", help="(MoE, --no-norm) the next layer's Engram gate (moe_demo.engram_nodes)")
ap.add_argument("--head", action="store_true", help="(MoE, the last layer) the LM head in the kernel (moe_demo.head_nodes)")
ap.add_argument("--copy-t", type=int, default=None, help="the layers of this T, built through dsv41_static_layer.layer_module")
a = ap.parse_args()
assert not a.engram or (a.kind == "moe" and a.no_norm), "--engram: --kind moe --no-norm"
SL = None
if a.copy_t is not None:   # (a process whose package demos are T = 8's: how the SGLang hook builds the layers of a larger T)
    sys.path.insert(0, HERE)
    import dsv41_static_layer   # noqa: E402
    SL = dsv41_static_layer.layer_module(a.copy_t)
    attn_demo, moe_demo = SL.attn_demo, SL.moe_demo
T, H, HC, EPS, HC_EPS, ITERS = attn_demo.T, 5120, 4, 1e-20, 1e-6, 20   # T: STATIC_TOKENS (the demos', default 8) or --copy-t
L, attention = a.layer, a.kind == "attn"
NG = a.gpus
devs = [torch.device("cuda", g) for g in range(NG)]
read = attn_weights.checkpoint_reader(a.checkpoint)
cfg = attn_weights.model_config(a.checkpoint)


def relrms(x, y):
    return ((x.double() - y.double()).square().mean().sqrt() / y.double().square().mean().sqrt()).item()


if attention:
    variant, ratio = attn_weights.variant_of(cfg, L), cfg["compress_ratios"][L]
    csrc, heads = L == cfg["candidate_source_layer"], 64 // NG
    top = 4096
    rows = (top + 2 + 255) // 256 * 256
    cap = max(((top + 1) // max(ratio, 1) + 255) // 256 * 256, attn_demo.NC)
    shards = [attn_weights.layer_tensors(read, cfg, L, NG, r, rows, d) for r, d in zip(range(NG), devs)]
    ws = [{**s, **attn_demo.state_tensors(variant, ratio, csrc, cap, d)} for s, d in zip(shards, devs)]

    def build(tag, flags):
        for wg in ws:
            attn_demo.random_inputs(wg, variant, ratio, top)
        return attn_demo.build(ws, variant, ratio, csrc, heads, os.path.join(a.out, tag), extra_flags=flags)
else:
    ws = [moe_weights.layer_tensors(read, L, NG, r, d) for r, d in zip(range(NG), devs)]
    for wg, rt in zip(ws, moe_weights.routed_tensors(read, L, NG, list(range(NG)), devs)):
        wg.update(rt)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(1)).bfloat16()
    for wg, d in zip(ws, devs):
        wg["x"] = x.to(d).contiguous()
        wg["y"] = torch.zeros(T, H, dtype=torch.bfloat16, device=d)

    def build(tag, flags):
        return moe_demo.build(ws, os.path.join(a.out, tag), extra_flags=flags)



sk, bufs, info = build("plain", a.flag)
Harness(sk).launch(timeout_s=60)
y = ws[0]["y"].cpu().clone()
sk.finalize()
print(f"L{L} {a.kind}: plain layer done, y rms {y.float().square().mean().sqrt():.4f}", flush=True)

kind = "attn" if attention else "ffn"
p = f"layers.{L}."
fn, base, scale = (read(p + f"hc_{kind}_{n}").float() for n in ("fn", "base", "scale"))
gamma = read("norm.weight" if a.head else (f"layers.{L}.ffn_norm.weight" if attention else f"layers.{L + 1}.attn_norm.weight")).bfloat16()
R = torch.randn(T, HC * H, generator=torch.Generator().manual_seed(7)).bfloat16()
for wg, d in zip(ws, devs):
    hi = fn.bfloat16()
    fn_w = torch.cat([hi, (fn - hi.float()).bfloat16(), torch.zeros(128 - 2 * fn.shape[0], fn.shape[1], dtype=torch.bfloat16)])
    wg["hc_fn_w"] = fn_w.to(d).contiguous()
    wg.update(streams=R.to(d).contiguous(), streams_out=torch.zeros(T, HC * H, dtype=torch.bfloat16, device=d),
              hc_fn=fn.to(d).contiguous(), hc_small=torch.cat([base, scale]).to(d).contiguous(),
              h_pre=torch.zeros(T, HC, device=d), x_out=torch.zeros(T, H, dtype=torch.bfloat16, device=d))
    if not a.no_norm:
        wg["gamma_next"] = gamma.to(d).contiguous()
if a.head:   # the LM head's tensors
    sys.path.insert(0, HERE)
    import head_demo   # noqa: E402
    for r, (wg, d) in enumerate(zip(ws, devs)):
        hw = head_demo.head_tensors(read, NG, r, d)
        wg.update({k: hw[k] for k in ("head_w", "logits", "head_ids") if k in hw})
if a.engram:   # the gate only, on random q x k weights and kv rows (the gathered buffer: GPU r's columns in rows [r T, r T + T))
    sys.path.insert(0, HERE)
    import dsv41_static_layer as sl   # noqa: E402
    sl = SL or sl
    g = torch.Generator().manual_seed(23)
    fake = {"wkv.weight": torch.zeros((HC + 1) * H, 6144).to(torch.float8_e4m3fn),
            "wkv.scale": torch.full(((HC + 1) * H // 32, 6144 // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            "q_weight": torch.ones(HC, H).bfloat16(), "k_weight": torch.ones(HC, H).bfloat16()}
    EG_QK = (1 + 0.1 * torch.randn(HC, H, generator=g)) * (1 + 0.1 * torch.randn(HC, H, generator=g))
    EG_KV = torch.randn(NG * T, (HC + 1) * H // NG, generator=g).bfloat16()
    for r, (wg, d) in enumerate(zip(ws, devs)):
        eg = sl.engram_tensors(lambda n: fake[n.split(".engram.")[1]], L + 1, NG, r, d)
        wg.update(eg_qk=EG_QK.to(d).contiguous(), streams_eg=eg["streams_eg"], eg_kv=EG_KV.to(d).contiguous())
sk, bufs, info = build("mhc", a.flag)
h = Harness(sk)
h.launch(timeout_s=60)
torch.cuda.synchronize()
print(f"mhc build: grids {info['grids']}", flush=True)

# the official formulas (model.py Block.hc_mixes, hc_post, hc_pre; kernel.py hc_split_sinkhorn), fp32
x = R.float()
mixes = (x @ fn.t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
pre = torch.sigmoid(mixes[:, :HC] * scale[0] + base[:HC]) + HC_EPS
post = 2 * torch.sigmoid(mixes[:, HC:2 * HC] * scale[1] + base[HC:2 * HC])
comb = (mixes[:, 2 * HC:].view(T, HC, HC) * scale[2] + base[2 * HC:].view(HC, HC)).softmax(-1) + HC_EPS
comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
for _ in range(ITERS - 1):
    comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
Rs = R.view(T, HC, H).float()
Rn = (post[:, :, None] * y.float()[:, None] +
      torch.einsum("tij,tic->tjc", comb, Rs)).bfloat16()
s = (pre[:, :, None] * Rn.float()).sum(1)
xn = (s.bfloat16().float() * torch.rsqrt(s.square().mean(-1, keepdim=True) + EPS) * gamma.float()).bfloat16()

coef = [b["hc_coef"].view(torch.float32).view(T, 32).cpu() for b in bufs]
got_pre = ws[0]["h_pre"].cpu()
print(f"pre relRMS {relrms(got_pre, pre):.2e} (coef buffer {relrms(coef[0][:, :HC], pre):.2e}), post {relrms(coef[0][:, HC:2 * HC], post):.2e}, "
      f"comb {relrms(coef[0][:, 2 * HC:2 * HC + HC * HC], comb.view(T, -1)):.2e}")
print(f"R' relRMS {relrms(ws[0]['streams_out'].cpu().view(T, HC, H).float(), Rn.float()):.2e}, equal bits "
      f"{(ws[0]['streams_out'].cpu().view(torch.int16) == Rn.view(T, -1).view(torch.int16)).float().mean().item():.4f}")
if not a.no_norm:
    print(f"x relRMS {relrms(ws[0]['x_out'].cpu().float(), xn.float()):.2e}, equal bits "
          f"{(ws[0]['x_out'].cpu().view(torch.int16) == xn.view(torch.int16)).float().mean().item():.4f}")
same = [torch.equal(wg["streams_out"].cpu().view(torch.int16), ws[0]["streams_out"].cpu().view(torch.int16)) for wg in ws[1:]]
print(f"R' the same bits on the other GPUs: {same}", flush=True)
if a.head and "head_w" in ws[0]:   # the kernel's own x (bf16) times head.weight in fp64, as bf16 (each GPU's row), then fp32
    W = read("head.weight")
    ref = (ws[0]["x_out"].cpu().double() @ W.double().T).to(torch.bfloat16).float()
    got = [wg["logits"].cpu() for wg in ws]
    print(f"head: logits relRMS {relrms(got[0], ref):.2e}, equal {(got[0] == ref).float().mean().item():.4f}, argmax equal "
          f"{(got[0].argmax(-1) == ref.argmax(-1)).float().mean().item():.3f}, the same on every GPU "
          f"{all(torch.equal(g, got[0]) for g in got[1:])}", flush=True)


def gate_ref(R1):   # model.py Engram.forward in fp32 on the kernel's R' and the kv rows given
    kv = torch.cat([EG_KV[r * T:(r + 1) * T] for r in range(NG)], 1)
    key, value = kv.split([HC * H, H], dim=-1)
    key = key.float().unflatten(-1, (HC, H))
    rstd = torch.rsqrt(R1.square().mean(-1) + EPS) * torch.rsqrt(key.square().mean(-1) + EPS)
    dot = (R1 * EG_QK * key).sum(-1) * rstd * H ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return gate, (R1 + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).bfloat16()


if a.engram:
    gate, ref = gate_ref(ws[0]["streams_out"].cpu().view(T, HC, H).float())
    got = [wg["streams_eg"].cpu().view(T, HC, H) for wg in ws]
    print(f"Engram gate: min {gate.min():.3f} max {gate.max():.3f}; R'' relRMS {relrms(got[0].float(), ref.float()):.2e}, "
          f"equal bits {(got[0].view(torch.int16) == ref.view(torch.int16)).float().mean().item():.5f}; the same bits on every "
          f"GPU {all(torch.equal(x.view(torch.int16), got[0].view(torch.int16)) for x in got[1:])}", flush=True)
    for i in range(3):   # new R per launch (the gate re-arms the kv rows it read: they are filled again before each launch)
        R2 = torch.randn(T, HC * H, generator=torch.Generator().manual_seed(100 + i)).bfloat16()
        for wg in ws:
            wg["streams"].copy_(R2)
            wg["eg_kv"].copy_(EG_KV)
            wg["streams_eg"].zero_()
        torch.cuda.synchronize()
        Harness(sk).launch(timeout_s=60)
        torch.cuda.synchronize()
        g2 = [wg["streams_eg"].cpu().view(T, HC, H) for wg in ws]
        _, rf = gate_ref(ws[0]["streams_out"].cpu().view(T, HC, H).float())
        print(f"Engram relaunch {i}: R'' relRMS {relrms(g2[0].float(), rf.float()):.2e}, every GPU the same "
              f"{all(torch.equal(x.view(torch.int16), g2[0].view(torch.int16)) for x in g2[1:])}", flush=True)
sk.finalize()
