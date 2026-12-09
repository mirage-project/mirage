"""DeepSeek-V3 MLA append + gather on the block-major KV pool: the rows read
back match what was appended, across a page boundary, and land only in the
layer's own member slot."""

import os
import sys

import torch

import mirage
from mirage.mpk.kvcache import build_kv_cache
from mirage.mpk.models.deepseek_v3.builder import kv_streams
from mirage.mpk.persistent_kernel import PersistentKernel

D_K = 576          # 512 latent + 64 rope
D_V = 512
ROPE_DIM = D_K - D_V
K_PE_ROW_STRIDE = 128   # the builder pads k_pe rows to 128

NUM_LAYERS = 4
PAGE_SIZE = 64
MAX_SEQ_LENGTH = 256
PROMPT_LEN = 100   # two pages, the second partial
MAX_BATCHED_TOKENS = 128
LAYERS_UNDER_TEST = (1, NUM_LAYERS)  # an ordinary layer and the MTP layer


class _Config:
    num_hidden_layers = NUM_LAYERS
    num_nextn_predict_layers = 1


def main():
    torch.manual_seed(0)
    plan = build_kv_cache(kv_streams(_Config(), world_size=1),
                          block_size=PAGE_SIZE, max_num_pages=8,
                          max_seq_length=MAX_SEQ_LENGTH,
                          max_num_batched_tokens=MAX_BATCHED_TOKENS,
                          verbose=False)

    num_workers, num_schedulers = mirage.get_configurations_from_gpu(0)
    params = PersistentKernel.get_default_init_parameters()
    params.update(test_mode=True, num_workers=num_workers,
                  num_local_schedulers=num_schedulers,
                  max_seq_length=MAX_SEQ_LENGTH,
                  max_num_batched_tokens=MAX_BATCHED_TOKENS, kv_plan=plan)
    params["meta_tensors"] = {"prompt_lengths": torch.tensor(
        [PROMPT_LEN], dtype=torch.int32, device="cuda")}
    pk = PersistentKernel(**params)

    cases = []
    for layer in LAYERS_UNDER_TEST:
        c_latent = torch.randn(MAX_BATCHED_TOKENS, D_V, dtype=torch.bfloat16,
                               device="cuda")
        k_pe = torch.randn(MAX_BATCHED_TOKENS, K_PE_ROW_STRIDE,
                           dtype=torch.bfloat16, device="cuda")
        out = torch.zeros(MAX_SEQ_LENGTH, D_K, dtype=torch.bfloat16,
                          device="cuda")
        kv = plan.attach(pk, layer)
        pk.mla_kv_gather_layer(
            c_latent_new=pk.attach_input(c_latent, name=f"L{layer}_c_latent"),
            k_pe_new=pk.attach_input(k_pe, name=f"L{layer}_k_pe"),
            paged_cache=kv["kv_cache"],
            contiguous_kv=pk.attach_input(out, name=f"L{layer}_kv"),
            mla_params=(D_K, D_V), group_id=kv["group_id"],
            grid_dim=(1, 1, 1), block_dim=(128, 1, 1))
        cases.append((layer, c_latent, k_pe, out))

    pk.compile(output_dir=os.path.dirname(os.path.abspath(__file__)))
    pk()
    torch.cuda.synchronize()

    ok = True
    for layer, c_latent, k_pe, out in cases:
        expect = torch.cat([c_latent[:PROMPT_LEN], k_pe[:PROMPT_LEN, :ROPE_DIM]],
                           dim=1)
        if not torch.equal(out[:PROMPT_LEN], expect):
            print(f"FAILED: layer {layer} did not read back its append")
            ok = False

    # A wrong page stride lands rows in another member's slot of the block.
    view = plan.stacked_views(0)["kv"]
    touched = {plan._layer_info(layer)[1] for layer in LAYERS_UNDER_TEST}
    written = [int((view[s].abs().sum(dim=-1) > 0).sum().item())
               for s in range(view.shape[0])]
    want = [PROMPT_LEN if s in touched else 0 for s in range(view.shape[0])]
    if written != want:
        print(f"FAILED: rows per slot {written}, expected {want}")
        ok = False

    pk.finalize()
    if not ok:
        sys.exit(1)
    print("PASSED")


if __name__ == "__main__":
    main()
