"""Hopper attention softmax regressions: mask sentinel and split-KV chunks.

Run on a free Hopper GPU. Builds a standalone wrapper in a temporary directory;
no model weights are required.
"""

import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch


def check_case(lib, active, context, mode, split):
    dev, bf16 = "cuda", torch.bfloat16
    qkv = torch.randn(8, 8, 4, 128, device=dev, dtype=bf16) * 0.2
    kc = torch.randn(512, 8, 128, device=dev, dtype=bf16) * 0.2
    vc = torch.randn_like(kc)
    if mode in ("sentinel", "below"):
        # Raw score -50000 (or just below): a valid key the old sentinel hid.
        key = -250 if mode == "sentinel" else -252
        qkv.zero_()
        kc.zero_()
        qkv[:active, :, :2, 0] = 200
        qkv[:active, :, 2, 0] = key
        qkv[:active, :, 3] = 1
        kc[:, :, 0] = key
        vc.fill_(1)
    elif mode == "split-boundary":
        # New tokens cross the 256-token chunk boundary; only the first new
        # token has a non-zero value.
        qkv.zero_()
        kc.zero_()
        vc.zero_()
        qkv[0, :, 3] = 128
    q = qkv[:active, :, :2].reshape(active, 16, 128).transpose(0, 1).float()
    k = torch.cat((kc[:context].transpose(0, 1),
                   qkv[:active, :, 2].transpose(0, 1)), dim=1).float()
    v = torch.cat((vc[:context].transpose(0, 1),
                   qkv[:active, :, 3].transpose(0, 1)), dim=1).float()
    scores = q @ k.repeat_interleave(2, 0).transpose(-1, -2) / 128**0.5
    future = (torch.arange(context + active, device=dev)[None, :]
              > context + torch.arange(active, device=dev)[:, None])
    prob = scores.masked_fill(future, -float("inf")).softmax(-1)
    ref = (prob @ v.repeat_interleave(2, 0)).transpose(0, 1).reshape(active, 2048)
    out = torch.full((8, 2048), float("nan"), device=dev, dtype=bf16)
    partial = torch.full((8, 8, 2, 2, 128), float("nan"), device=dev, dtype=bf16)
    lse = torch.full((8, 8, 2, 2), float("nan"), device=dev)
    meta = [torch.tensor(a, device=dev, dtype=torch.int32)
            for a in ([0, active], [0, 1], [0], [context + active])]
    rc = lib.enqueue(*[t.data_ptr() for t in (qkv, kc, vc, out, partial, lse, *meta)],
                     int(split))
    assert rc == 0, f"CUDA error {rc}"
    torch.cuda.synchronize()
    finite = torch.isfinite(out[:active]).all().item()
    error = (out[:active].float() - ref).abs().max().item()
    ok = finite and error < 0.02 and torch.isnan(out[active:]).all().item()
    print(f"mode={mode} split={split} active={active} context={context} "
          f"finite={finite} max_error={error:.6f} {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


CASES = [
    (7, 63, "random", False),
    (8, 300, "random", True),
    (1, 0, "sentinel", False),
    (7, 256, "sentinel", True),
    (1, 0, "below", False),
    (7, 250, "split-boundary", True),
]


def main():
    if torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit("This regression test requires Hopper (sm90).")
    root = Path(__file__).resolve().parents[3]
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise SystemExit("nvcc is required to build the test wrapper.")
    with tempfile.TemporaryDirectory(prefix="mirage-attention-softmax-") as build:
        library = Path(build) / "attention_softmax.so"
        subprocess.run([
            nvcc, str(Path(__file__).with_name("attention_softmax_wrapper.cu")),
            "-o", str(library), "-shared", "-Xcompiler", "-fPIC", "-std=c++20",
            "-O3", "-gencode", "arch=compute_90a,code=sm_90a",
            "-DMIRAGE_BACKEND_USE_CUDA", "-DMIRAGE_GRACE_HOPPER",
            "-DMPK_TARGET_CC=90", f"-I{root / 'include'}",
            f"-I{root / 'include/mirage/persistent_kernel'}",
            f"-I{root / 'deps/cutlass/include'}", "--expt-relaxed-constexpr",
        ], check=True)
        lib = ctypes.CDLL(str(library))
        lib.enqueue.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int]
        torch.manual_seed(0)
        results = [check_case(lib, *case) for case in CASES]
    assert all(results), "Hopper attention softmax regression failed"
    print(f"Passed {len(results)} cases.")


if __name__ == "__main__":
    main()
