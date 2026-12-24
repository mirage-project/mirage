"""Shared helpers for the Hopper finite-mask attention tests."""

import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch


ROOT = Path(__file__).resolve().parents[3]
POINTERS = ("qkv", "kc", "vc", "output", "partial", "lse", "q_scale",
            "k_scale", "cos", "sin", "qo", "pi", "pages", "last")


def build(root, library, finite_mask=False):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required")
    command = [
        nvcc, str(Path(__file__).with_name("attention_finite_mask_wrapper.cu")),
        "-o", str(library), "-shared", "-Xcompiler", "-fPIC", "-std=c++20",
        "-O3", "-gencode", "arch=compute_90a,code=sm_90a",
        "-DMIRAGE_BACKEND_USE_CUDA", "-DMIRAGE_GRACE_HOPPER",
        "-DMPK_TARGET_CC=90", f"-I{root / 'include'}",
        f"-I{root / 'include/mirage/persistent_kernel'}",
        f"-I{ROOT / 'deps/cutlass/include'}", "--expt-relaxed-constexpr", "-lcuda",
    ]
    if finite_mask:
        command.append("-DMIRAGE_FINITE_REFERENCE_MASK=1")
    subprocess.run(command, check=True)
    return command


def load(library):
    lib = ctypes.CDLL(str(library))
    lib.enqueue.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.enqueue.restype = ctypes.c_int
    lib.resources.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.resources.restype = ctypes.c_int
    lib.merge_only.argtypes = [ctypes.c_void_p] * 7
    lib.merge_only.restype = ctypes.c_int
    assert lib.configure() == 0
    return lib


def norm_rotate(x, weight, cos, sin):
    x = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True)
                                + 1e-6)).to(x.dtype) * weight
    half = torch.cat((-x[..., 64:], x[..., :64]), dim=-1)
    return x * cos + half * sin


def make_case(active, context, mode, split):
    dtype, device = torch.bfloat16, "cuda"
    qkv = torch.randn((8, 8, 4, 128), device=device, dtype=dtype) * 0.2
    kc = torch.randn((512, 8, 128), device=device, dtype=dtype) * 0.2
    vc = torch.randn_like(kc)
    q_scale = torch.ones(128, device=device, dtype=dtype)
    k_scale = torch.ones_like(q_scale)
    normalized = mode in ("normalized", "normalized-below")
    if mode in ("sentinel", "below", "deep-negative"):
        query, key = {"sentinel": (200, -250), "below": (200, -252),
                      "deep-negative": (512, -1024)}[mode]
        qkv.zero_()
        qkv[:active, :, :2, 0] = query
        qkv[:active, :, 2, 0] = key
        qkv[:active, :, 3, :] = 1
        kc.zero_()
        kc[:, :, 0] = key
        vc.fill_(1)
    elif mode == "normalized-below":
        qkv.fill_(1)
        q_scale.fill_(20)
        k_scale.fill_(-20)
        vc.fill_(1)
        assert context == 0
    elif mode == "split-boundary":
        qkv.zero_()
        kc.zero_()
        vc.zero_()
        qkv[0, :, 3, :] = 128
    elif mode in ("nan", "positive-infinity", "negative-infinity"):
        qkv.fill_(1)
        qkv[:active, :, 2, :] = {
            "nan": float("nan"), "positive-infinity": float("inf"),
            "negative-infinity": -float("inf"),
        }[mode]
        assert context == 0
    frequency = 1.0 / (1e6 ** (torch.arange(0, 128, 2, device=device).float() / 128))
    angle = torch.arange(512, device=device).float()[:, None] * frequency[None, :]
    angle = torch.cat((angle, angle), dim=-1)
    cos, sin = angle.cos().to(dtype), angle.sin().to(dtype)
    q = qkv[:active, :, :2].reshape(active, 16, 128).transpose(0, 1)
    new_k = qkv[:active, :, 2].transpose(0, 1)
    if normalized:
        q = norm_rotate(q, q_scale, cos[context:context + active],
                        sin[context:context + active])
        new_k = norm_rotate(new_k, k_scale, cos[context:context + active],
                            sin[context:context + active])
    k = torch.cat((kc[:context].transpose(0, 1), new_k), dim=1)
    v = torch.cat((vc[:context].transpose(0, 1),
                   qkv[:active, :, 3].transpose(0, 1)), dim=1)
    scores = q.float() @ k.repeat_interleave(2, 0).float().transpose(-1, -2)
    scores *= 128 ** -0.5
    future = (torch.arange(context + active, device=device)[None, :]
              > context + torch.arange(active, device=device)[:, None])
    probabilities = scores.masked_fill(future, -float("inf")).softmax(-1)
    reference = (probabilities @ v.repeat_interleave(2, 0).float())
    reference = reference.transpose(0, 1).reshape(active, 2048)
    if mode == "negative-infinity":
        # Preserve the helper's existing all-negative-infinity convention.
        reference.zero_()
    result = {
        "qkv": qkv, "kc": kc, "vc": vc,
        "output": torch.full((8, 2048), float("nan"), device=device, dtype=dtype),
        "partial": torch.full((8, 8, 2, 2, 128), float("nan"), device=device, dtype=dtype),
        "lse": torch.full((8, 8, 2, 2), float("nan"), device=device),
        "q_scale": q_scale, "k_scale": k_scale, "cos": cos, "sin": sin,
        "reference": reference, "active": active, "context": context,
        "mode": mode, "split": split, "normalized": normalized,
    }
    for name, values in zip(("qo", "pi", "pages", "last"),
                            ([0, active], [0, 1], [0], [context + active])):
        result[name] = torch.tensor(values, device=device, dtype=torch.int32)
    if mode.startswith("merge-"):
        result["lse"].fill_(-float("inf"))
        if mode == "merge-deep":
            result["lse"][0].fill_(-1e6)
            result["partial"][0, :, 0].fill_(3)
            result["partial"][0, :, 1].fill_(5)
            expected = 4
        elif mode == "merge-empty":
            result["lse"][0, :, 1].fill_(0)
            result["partial"][0, :, 1].fill_(7)
            expected = 7
        else:
            expected = 0
        result["reference"] = torch.full((active, 2048), expected, device=device)
    return result


def enqueue(lib, case, poison=True):
    result = lib.enqueue(*[case[name].data_ptr() for name in POINTERS],
                         int(case["split"]), int(case["normalized"]), int(poison),
                         torch.cuda.current_stream().cuda_stream)
    assert result == 0, f"CUDA error {result}"
