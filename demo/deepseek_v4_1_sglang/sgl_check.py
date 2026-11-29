"""DeepSeek-V4.1-Flash on SGLang, eager (no CUDA graphs): a few decode steps of --bs requests, for the static layers' check mode.
With DSV41_STATIC_CHECK=1 dsv41_static_hook runs SGLang's sublayer and the static one on the same input at each decode step and
rank 0 prints their relRMS (each sublayer's y, R' and next input; with every layer static also Engram's R'' and the LM head's
logits), for DSV41_STATIC_CHECK_STEPS steps; DSV41_STATIC_KEEP=sgl (the default) passes SGLang's output on.

DSV41_STATIC_CHECK=1 PYTHONPATH=boot DSV41_STATIC_ATTN=all DSV41_STATIC_MOE=all SGLANG_DSV4_KV_LAYOUT=v41_new \\
    python sgl_check.py --model DIR [--bs 8] [--steps 6] [--prompt-words 0]
"""
import argparse

import sglang as sgl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--bs", type=int, default=8, help="requests: decode steps of this many rows (1, 2, 4, 8, 16, 32 or 64 in check mode)")
    ap.add_argument("--steps", type=int, default=6, help="new tokens")
    ap.add_argument("--prompt-words", type=int, default=0, help="filler words before the task: longer contexts")
    ap.add_argument("--max-total-tokens", type=int, default=65536)
    ap.add_argument("--override", default=None, help="json_model_override_args (e.g. the layers of a local checkpoint of a few)")
    ap.add_argument("--no-swa-replay", action="store_true", help="enable_decoder_swa_bounded_replay off (such a checkpoint)")
    a = ap.parse_args()
    extra = {}
    if a.override:
        extra["json_model_override_args"] = a.override
    if a.no_swa_replay:
        extra["enable_decoder_swa_bounded_replay"] = False
    filler = " ".join(f"item{j}" for j in range(a.prompt_words))
    prompts = [f"Request {i}: {filler} Write a long story about the history of computing, chapter {i}." for i in range(a.bs)]
    llm = sgl.Engine(model_path=a.model, tp_size=a.tp, max_running_requests=a.bs, context_length=8192, mem_fraction_static=0.6,
                     max_total_tokens=a.max_total_tokens, trust_remote_code=True, disable_radix_cache=True,
                     disable_cuda_graph=True, log_level="warning", **extra)
    out = llm.generate(prompts, {"max_new_tokens": a.steps, "ignore_eos": True, "temperature": 0.0})
    for i, o in enumerate(out[:3]):
        print(f"output {i}:", repr(o["text"]), flush=True)
    llm.shutdown()


if __name__ == "__main__":
    main()
