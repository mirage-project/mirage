"""DeepSeek-V4.1-Flash decode on SGLang, one engine per run (one batch size): bs prompts of each --prompt-tokens length, --tokens
new tokens each, CUDA graphs, plain decode (the model has no MTP). Per prompt length (median over --reps): the wall time of the bs
requests' --tokens new tokens (the time of 1 new token subtracted: the prefill), us per output token per request and tokens/s
over the batch. The prompts are cut to the token count with the model's tokenizer (filler words before the task). With the
static layers (DSV41_STATIC_*: ../boot/sitecustomize.py) the hook replaces SGLang's layers. --profile: then --profile-steps
forward steps under the CUDA profiler API, for nsys (the comparison with SGLang: ../README.md).

python dsv41_bench.py --model DIR --bs 8 [--prompt-tokens 4000] [--tokens 256] [--reps 3] [--ctx 8448] [--max-total-tokens N]
    [--print-all] [--profile [--profile-steps 24] [--profile-tokens 96]]
"""
import argparse
import statistics
import time

import sglang as sgl

# (PR #819's demo/glm53_flash/sglang_dsa/sgl_spec_bench.py for DSv4.1-Flash: the engine arguments, plain decode only, a hash of
# every row's output after each generate call)
TASK = " Write a long story about the history of computing, chapter {i}."


def _row_hash(o: dict) -> str:
    """8 hex digits of the md5 of a request's whole output (its token ids when SGLang gives them, else its text)."""
    import hashlib
    ids = o.get("output_ids")
    data = (",".join(map(str, ids)) if ids else o.get("text", "")).encode()
    return hashlib.md5(data).hexdigest()[:8]


def prompts_of(tok, n_tokens: int, bs: int) -> list:
    """bs prompts of n_tokens tokens each (request i: filler words cut to the count, then the task)."""
    out = []
    for i in range(bs):
        head, tail = f"Request {i}:", TASK.format(i=i)
        lo, hi = 0, max(8, n_tokens)
        while lo < hi:   # the filler word count whose prompt has <= n_tokens tokens
            mid = (lo + hi + 1) // 2
            filler = " ".join(f"item{j}" for j in range(mid))
            if len(tok.encode(f"{head} {filler}{tail}", add_special_tokens=False)) <= n_tokens:
                lo = mid
            else:
                hi = mid - 1
        filler = " ".join(f"item{j}" for j in range(lo))
        out.append(f"{head} {filler}{tail}" if lo else head + tail)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the checkpoint (SGLang's model path)")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--bs", type=int, required=True)
    ap.add_argument("--prompt-tokens", type=int, nargs="+", default=[4000])
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=8448, help="context_length (8448: 2048 index pools, as 8192)")
    ap.add_argument("--max-total-tokens", type=int, default=None)
    ap.add_argument("--profile", action="store_true", help="then --profile-steps forward steps under the CUDA profiler API "
                    "(nsys), the last prompt length's prompts with --profile-tokens new tokens")
    ap.add_argument("--profile-steps", type=int, default=24)
    ap.add_argument("--profile-tokens", type=int, default=96)
    ap.add_argument("--print-all", action="store_true", help="every request's first characters and every row's output hash")
    ap.add_argument("--override", default=None, help="json_model_override_args (e.g. the layers of a local checkpoint of a few)")
    ap.add_argument("--no-swa-replay", action="store_true", help="enable_decoder_swa_bounded_replay off (such a checkpoint)")
    args = ap.parse_args()
    extra = {} if args.max_total_tokens is None else {"max_total_tokens": args.max_total_tokens}
    # (the changes against #819's script: no GLM backend arguments (dsa_prefill_backend, dsa_decode_backend, kv_cache_dtype,
    # moe_runner_backend: SGLang's own DSv4.1 defaults), trust_remote_code)
    if args.override:
        extra["json_model_override_args"] = args.override
    if args.no_swa_replay:
        extra["enable_decoder_swa_bounded_replay"] = False
    llm = sgl.Engine(model_path=args.model, tp_size=args.tp, max_running_requests=args.bs,
                     cuda_graph_max_bs_decode=args.bs, context_length=args.ctx, mem_fraction_static=0.6,
                     trust_remote_code=True, disable_radix_cache=True, log_level="warning", **extra)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    sp = {"max_new_tokens": args.tokens, "ignore_eos": True, "temperature": 0.0}
    for n in args.prompt_tokens:
        prompts = prompts_of(tok, n, args.bs)
        out = llm.generate(prompts, sp)   # warm-up (the CUDA graphs of this batch size)
        times = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            llm.generate(prompts, {**sp, "max_new_tokens": 1})
            t1 = time.perf_counter()
            out = llm.generate(prompts, sp)
            t2 = time.perf_counter()
            times.append((t2 - t1) - (t1 - t0))
        wall = statistics.median(times)
        got = out[0]["meta_info"]["prompt_tokens"]
        line = (f"bs {args.bs} prompt {got} tokens ({n} asked), {args.tokens} new: wall {wall * 1e6:.1f} us "
                f"(reps {', '.join(f'{t * 1e6:.1f}' for t in times)}), {wall / (args.tokens - 1) * 1e6:.1f} us per output token "
                f"per request, {args.bs * (args.tokens - 1) / wall:.1f} tok/s")
        print(line, flush=True)
        print("output 0:", repr(out[0]["text"][:120]), flush=True)
        if args.print_all:
            for i, o in enumerate(out[1:], 1):
                print(f"output {i}:", repr(o["text"][:60]), flush=True)
            print("hashes:", " ".join(_row_hash(o) for o in out), flush=True)   # (every row's whole output: arms compare)
    if args.profile:
        prompts = prompts_of(tok, args.prompt_tokens[-1], args.bs)
        llm.start_profile(activities=["CUDA_PROFILER"], num_steps=args.profile_steps)
        pout = llm.generate(prompts, {**sp, "max_new_tokens": args.profile_tokens})
        # the profiled steps' outputs: two runs whose hashes are equal made the same tokens, so their traced decode steps
        # compare one by one
        print("profiled hashes:", " ".join(_row_hash(o) for o in pout), flush=True)
        try:
            llm.stop_profile()
        except Exception as e:
            print("stop_profile:", e)
    llm.shutdown()


if __name__ == "__main__":
    main()
