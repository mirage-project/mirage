"""Argmax with exact ties: the lowest token id must win.

Each argmax_partial task scans its chunk with a thread stride of 128, so the
candidate a lane holds is not ordered by token id across lanes: lane 0 holds
offset 128 and lane 5 holds offset 5. If a tie between lanes is kept by the
lower lane, the winner depends on how the vocabulary is chunked rather than
on the token id, and differs from torch.argmax, which returns the first index.

Rows 0 and 1 tie two positions inside one chunk where the lower id sits in
the higher lane (within one warp, and across warps). Row 2 ties positions in
adjacent chunks, row 3 has a unique maximum.
"""

import os
import sys

import torch

import mirage
from mirage.mpk.persistent_kernel import PersistentKernel

BATCH = 4
VOCAB = 153600
NUM_TASKS = 96
CHUNK = VOCAB // NUM_TASKS  # 1600
C = 37 * CHUNK
TIES = [
    (C + 5, C + 128),  # lanes 5 and 0, warp 0
    (C + 40, C + 131),  # lane 40 (warp 1) and lane 3 (warp 0)
    (C + 100, C + CHUNK),  # adjacent chunks
    (C + 77,),  # unique maximum
]


def main():
    torch.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16

    num_workers, num_schedulers = mirage.get_configurations_from_gpu(0)
    params = PersistentKernel.get_default_init_parameters()
    qo_indptr = torch.zeros(BATCH + 1, dtype=torch.int32, device=device)
    qo_indptr[BATCH] = BATCH
    params.update(test_mode=True, num_workers=num_workers,
                  num_local_schedulers=num_schedulers,
                  max_num_batched_tokens=BATCH, max_num_batched_requests=BATCH,
                  max_num_pages=BATCH,
                  meta_tensors={"qo_indptr_buffer": qo_indptr})
    pk = PersistentKernel(**params)

    logits = -torch.rand(BATCH, VOCAB, dtype=dtype, device=device) - 0.5
    for row, idxs in enumerate(TIES):
        for idx in idxs:
            logits[row, idx] = -0.25

    part_val = torch.zeros(BATCH, NUM_TASKS, dtype=dtype, device=device)
    part_idx = torch.zeros(BATCH, NUM_TASKS, dtype=torch.int64, device=device)
    out = torch.zeros(BATCH, 1, dtype=torch.int64, device=device)

    d_val = pk.attach_input(part_val, name="part_val")
    d_idx = pk.attach_input(part_idx, name="part_idx")
    pk.argmax_partial_layer(
        input=pk.attach_input(logits, name="logits"),
        output=(d_val, d_idx),
        grid_dim=(NUM_TASKS, 1, 1), block_dim=(128, 1, 1),
        vocab_size=VOCAB)
    pk.argmax_reduce_layer(
        input=(d_val, d_idx),
        output=pk.attach_input(out, name="argmax_out"),
        grid_dim=(1, 1, 1), block_dim=(128, 1, 1))

    print("Compiling test kernel...")
    pk.compile(output_dir=os.path.dirname(os.path.abspath(__file__)))
    print("Running test kernel...")
    pk()
    torch.cuda.synchronize()

    ref = logits.float().argmax(dim=-1).cpu()
    got = out.squeeze(1).cpu()
    ok = True
    for row in range(BATCH):
        expected = min(TIES[row])
        status = "ok" if got[row].item() == expected else "FAILED"
        print(f"[row {row}] candidates {TIES[row]} expected {expected} "
              f"torch {ref[row].item()} got {got[row].item()} {status}")
        if got[row].item() != expected or ref[row].item() != expected:
            ok = False

    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
