# DeepSeek-V4.1-Flash on the static megakernel

The decode steps of DeepSeek-V4.1-Flash in SGLang, TP4, with each attention and MoE sublayer one static-megakernel kernel per
GPU. Each kernel ends its sublayer: the TP all-reduce (by multicast) and mHC's post, which computes the next sublayer's input,
run in it. The attention kernel before an Engram layer also looks that layer's n-gram rows up and computes its kv, and the MoE
kernel before it applies the gate. With every layer static, the last MoE kernel also computes the logits and each token's
greedy next token.

| Directory | What it holds |
|---|---|
| `demo/deepseek_v4_1_csa2` | The attention layer in its five variants (`swa` layers 0-1, `reuse`, `reindex` 24 / 28 / 32 / 36, `full_r2` 2 / 8 / 14, `full_r1` 20): its graph, the hand plan, and the check against the official implementation (`golden_dump.py` writes the cases) |
| `demo/deepseek_v4_1_moe` | The MoE layer (384 routed experts in MXFP4, top 6, one shared expert; each GPU holds a TP shard of every expert), the Engram gate and the LM head nodes |
| `demo/deepseek_v4_1_sglang` | The SGLang integration (`dsv41_static_layer.py`, `dsv41_static_hook.py`, `boot/sitecustomize.py`), the checks and the benchmark (`bench/`) |

A decode step of n rows runs the layers of the smallest T in 1, 2, 4, 8, 16, 32 and 64 that holds n rows; the rows past n are
idle, as SGLang pads a CUDA graph. `DSV41_STATIC_T` picks the T beside 8 (default `1,2,4,16,32,64`); without 1, 2 and 4 a step
of 1, 2 or 4 rows runs the layers of T = 8, the MoE layer in a build of that many live rows. The static layers serve positions
up to `DSV41_STATIC_MAX_POS` (default 4607).

## Setup

- 4 x B300: the static MoE keeps its own copy of the experts, which with 40 layers does not fit next to SGLang's on a B200.
- SGLang at commit `240f2a0a64` in its own venv; mirage built from this branch; `nvcc` and `nsys` on `PATH`. When mirage was
  built in another venv than SGLang's, put that venv's `site-packages/z3/lib` on `LD_LIBRARY_PATH`.
- `M`: the DeepSeek-V4.1-Flash checkpoint (40 layers, with its `inference/` directory).

```bash
export MIRAGE=/path/to/this/checkout M=/path/to/DeepSeek-V4.1-Flash
D=$MIRAGE/demo GOLDEN=/path/to/golden   # GOLDEN: where golden_dump.py writes the attention cases
STATIC="PYTHONPATH=$D/deepseek_v4_1_sglang/boot DSV41_STATIC_ROOT=$MIRAGE DSV41_STATIC_ATTN=all DSV41_STATIC_MOE=all \
    SGLANG_DSV4_KV_LAYOUT=v41_new"
```

`DSV41_STATIC_ATTN` and `DSV41_STATIC_MOE` take `all` or a list of layer ids; the LM head runs in the kernel when both are
`all`. The first run builds the kernels of every T, which takes some minutes; later runs take them from
`build/sgl_static_dsv41/cache` (`DSV41_STATIC_OUT`).

## Checks

```bash
# the attention layer against the official implementation: the cases (DeepSeek's inference/ code on random inputs, about
# 8 GB), then a layer of each variant at T = 8 (STATIC_TOKENS=16, 32 or 64: the T rows as copies of the cases' 8)
python $D/deepseek_v4_1_csa2/golden_dump.py --checkpoint $M --out $GOLDEN
python $D/deepseek_v4_1_csa2/demo.py --checkpoint $M --layer 2 --tp 4 --golden $GOLDEN
# the MoE layer on 4 GPUs: each GPU's partial against fp64, y the same on every GPU
python $D/deepseek_v4_1_moe/demo.py --checkpoint $M --layer 3 --gpus 4
# mHC in the kernels against the official formulas, 4 GPUs: an attention and a MoE sublayer, the LM head in the last MoE
# kernel, the Engram gate
python $D/deepseek_v4_1_sglang/mhc_check.py --checkpoint $M --layer 3 --kind attn
python $D/deepseek_v4_1_sglang/mhc_check.py --checkpoint $M --layer 3 --kind moe
python $D/deepseek_v4_1_sglang/mhc_check.py --checkpoint $M --layer 39 --kind moe --head
python $D/deepseek_v4_1_sglang/mhc_check.py --checkpoint $M --layer 13 --kind moe --no-norm --engram
# in SGLang, eager: each static sublayer against SGLang's own on the same input (relRMS printed by rank 0)
env $STATIC DSV41_STATIC_CHECK=1 python $D/deepseek_v4_1_sglang/sgl_check.py --model $M --bs 8
# GSM8K through SGLang, with the static layers and without (test.jsonl: GSM8K's test split, e.g. openai/gsm8k)
env $STATIC python $D/deepseek_v4_1_sglang/sgl_gsm8k.py --model $M --data-path test.jsonl --bs 64
python $D/deepseek_v4_1_sglang/sgl_gsm8k.py --model $M --data-path test.jsonl --bs 64
```

## The comparison with SGLang

One SGLang engine per batch size, prompts of 256 tokens, 256 new tokens, CUDA graphs. Under nsys with the CUDA graph trace,
the bench traces the first 64 forward steps of one generate call; `period.py` takes the decode step as the period of the
forward graph, from the start of one replay to the start of the next. Run the static layers and SGLang one after the other on
the same machine: SGLang's own period differs by about 30 us from machine to machine. SGLang's side runs its default KV
layout; `$STATIC` sets `v41_new`, the layout the static layers read.

```bash
NS="nsys profile --force-overwrite true --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda,nvtx \
    --cuda-graph-trace=graph --trace-fork-before-exec=true"
for bs in 1 2 4 8 16 32 64; do
  ARGS="--model $M --bs $bs --prompt-tokens 256 --max-total-tokens 81920 --reps 1 --profile --profile-steps 64 --profile-tokens 256"
  env $STATIC $NS -o static_bs$bs python $D/deepseek_v4_1_sglang/bench/dsv41_bench.py $ARGS > static_bs$bs.log 2>&1
  $NS -o sglang_bs$bs python $D/deepseek_v4_1_sglang/bench/dsv41_bench.py $ARGS > sglang_bs$bs.log 2>&1
done
for bs in 1 2 4 8 16 32 64; do for n in static_bs$bs sglang_bs$bs; do
  nsys export --type sqlite --force-overwrite true -o $n.sqlite $n.nsys-rep > /dev/null
  echo "$n: $(python $D/deepseek_v4_1_sglang/bench/period.py $n.sqlite | grep '^forward graph')"
done; done
```

`static_bs*.log` must contain `first static decode step (L0): in a CUDA graph capture`; without it the static layers did not
run. The speedup is SGLang's `period median` divided by the static layers' `period median`, minus 1. The two sides make
different tokens (Engram and the head add in other fp32 orders), and the step time depends a little on the text. The bench's
`wall` line is not part of the comparison: with `--reps 1` it is the difference of two generate calls, and a host delay
in one of them can put it seconds off, even below 0.

## Results

Modal, 4 x B300, the 40-layer model, SGLang `240f2a0a64`, the commands above: one job, per batch size the static layers,
then SGLang. The decode step is the forward graph's period median.

| bs | SGLang (us) | static layers (us) | speedup |
|---|---|---|---|
| 1 | 3294.4 | 3163.6 | +4.13 % |
| 2 | 3317.7 | 3262.4 | +1.70 % |
| 4 | 3737.4 | 3315.7 | +12.72 % |
| 8 | 4249.6 | 3482.4 | +22.03 % |
| 16 | 5346.1 | 4274.2 | +25.08 % |
| 32 | 6880.5 | 6036.6 | +13.98 % |
| 64 | 9045.0 | 8294.4 | +9.05 % |

GSM8K (`sgl_gsm8k.py --bs 64`: 200 questions, 5 shots, greedy): the static layers 0.905 (181/200, 1 invalid), SGLang
0.900 (180/200).
