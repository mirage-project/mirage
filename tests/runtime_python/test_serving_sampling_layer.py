"""Synthetic logits through the production online_pinned serving sampling task."""

import os
import shutil
from collections import Counter
from types import SimpleNamespace

import mirage
import numpy as np
import pytest
import torch

from mirage.engine.model_runner import ModelRunner
from mirage.engine.sampling import SamplingParams
from mirage.mpk.online_pinned_runtime import OnlinePinnedRuntime
from mirage.mpk.persistent_kernel import CyTBGraph, PersistentKernel, TBGraph


REAL_VOCAB = 32761
TOKEN_IDS = [0, 8193, 17001, 32760]
LOGITS = np.full(REAL_VOCAB, -30, dtype=np.float32)
LOGITS[TOKEN_IDS] = [-1, -1.4, -1.8, -2.2]


@pytest.mark.parametrize("temperature,expected", [
    (1e-100, 0), (1e-8, 0), (1e-6, 1e-6), (.8, .8),
])
def test_temperature_validation(temperature, expected):
    assert SamplingParams(temperature=temperature).temperature == expected


@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_temperature_rejected(temperature):
    with pytest.raises(ValueError):
        SamplingParams(temperature=temperature)


@pytest.mark.parametrize("token", [-1, REAL_VOCAB])
def test_bias_outside_model_vocabulary_rejected(token):
    params = SamplingParams(logit_bias={token: 1})
    with pytest.raises(ValueError, match="logit_bias token ID"):
        params.pack(1, 16, REAL_VOCAB, [])


@pytest.mark.parametrize("token", [0, REAL_VOCAB - 1])
def test_bias_vocabulary_endpoints(token):
    SamplingParams(logit_bias={token: 1}).pack(1, 16, REAL_VOCAB, [])


@pytest.fixture(scope="module", params=[torch.bfloat16, torch.float32],
                ids=["bf16", "fp32"])
def logits_dtype(request):
    return request.param


@pytest.fixture(scope="module", params=[(32768, None), (153600, None), (153600, 2)],
                ids=["32k-vocab", "large-vocab", "two-workers"])
def sample(request, tmp_path_factory, logits_dtype):
    if not torch.cuda.is_available() or not shutil.which("nvcc"):
        pytest.skip("CUDA and nvcc are required")

    workdir = pytest.MonkeyPatch()
    workdir.chdir(tmp_path_factory.mktemp("serving_sampling"))
    # The generic copy helper is included by default only on Blackwell.
    workdir.setenv(
        "NVCC_PREPEND_FLAGS",
        os.environ.get("NVCC_PREPEND_FLAGS", "") +
        " -include mirage/persistent_kernel/tasks/speculative_decoding/eagle3_ops.cuh",
    )
    request.addfinalizer(workdir.undo)

    device = torch.cuda.current_device()
    workers, schedulers = mirage.get_configurations_from_gpu(device)
    padded_vocab, worker_limit = request.param
    if worker_limit is not None:
        workers, schedulers = worker_limit, 4
    capacity = 32
    config = SimpleNamespace(max_num_batched_requests=capacity,
                             max_num_batched_tokens=capacity,
                             max_seq_length=16, max_num_pages=capacity,
                             pinned_ring_capacity=64)
    meta = ModelRunner._allocate_meta_tensors(config)
    params = PersistentKernel.get_default_init_parameters()
    params.update(mode="online_pinned", test_mode=True, num_workers=workers,
                  num_local_schedulers=schedulers,
                  max_num_batched_requests=capacity,
                  max_num_batched_tokens=capacity,
                  max_seq_length=config.max_seq_length,
                  max_num_pages=config.max_num_pages, page_size=16,
                  pinned_ring_capacity=config.pinned_ring_capacity,
                  meta_tensors=meta)
    pk = PersistentKernel(**params)
    logits = torch.zeros(capacity, padded_vocab, dtype=logits_dtype, device=device)
    logits[:, :len(LOGITS)] = torch.tensor(LOGITS, dtype=logits_dtype, device=device)
    output = meta["output_tokens"]
    source = pk.attach_input(logits, name="logits_source")
    sampled_logits = pk.attach_input(torch.empty_like(logits), name="logits")
    # Refresh logits every step, as the LM head does in a real model. The
    # existing copy task copies BF16 words; FP32 rows contain twice as many.
    copy = TBGraph(CyTBGraph((capacity, 1, 1), (128, 1, 1), 1, 64))
    copy.new_input(source, (0, -1, -1), -1, True)
    copy.new_input(sampled_logits, (0, -1, -1), -1, True)
    pk.kn_graph.customized([source, sampled_logits], copy)
    words = padded_vocab * (2 if logits_dtype == torch.float32 else 1)
    pk.kn_graph.register_task(copy, "copy", [1, words])
    pk.serving_sampling_layer(
        sampled_logits, pk.attach_input(output, name="output")
    )
    pk.compile()

    adapter = SimpleNamespace(metadata=SimpleNamespace(mode="online_pinned"),
                              pinned_ring_capacity=config.pinned_ring_capacity,
                              total_num_requests=capacity, persistent_kernel=pk,
                              **meta)
    runtime = OnlinePinnedRuntime(adapter)
    runtime.reset()
    runtime.start()
    pk()
    next_rid = 0

    def draw(settings, seeds=range(512), history=(), prompt_len=0, max_new_tokens=1,
             logits_values=None, return_sequences=False):
        nonlocal next_rid
        # Previous draws have finished and released all requests. Complete the
        # input copy before admitting the next batch; persistent workers use
        # their own nonblocking streams.
        values = LOGITS if logits_values is None else logits_values
        values = torch.as_tensor(values, dtype=logits_dtype, device=device)
        logits.fill_(100)  # Deliberately high padding must remain excluded.
        logits[:, :REAL_VOCAB].copy_(values.expand(capacity, -1))
        torch.cuda.current_stream().synchronize()
        # The online path requires a nonempty prompt.
        prompt = list(history[:prompt_len]) or [REAL_VOCAB - 1]
        seeds = list(seeds)
        result = []
        for begin in range(0, len(seeds), capacity):
            requests = []
            for seed in seeds[begin:begin + capacity]:
                rid = next_rid
                next_rid += 1
                sampling = SamplingParams(**settings, seed=seed,
                                          max_new_tokens=max_new_tokens)
                payload = sampling.pack(len(prompt), config.max_seq_length, REAL_VOCAB, [])
                assert runtime.submit(rid, torch.tensor(prompt, dtype=torch.int64),
                                      generation_config=payload)
                requests.append(rid)
            for rid in requests:
                row, step = runtime.wait_for_request(rid, timeout=60)
                assert runtime.finish_reason(row) == "length"
                tokens = runtime.read_tokens_at_row(row, step)[len(prompt):].tolist()
                result.append(tokens if return_sequences else tokens[-1])
                assert runtime.release_request(rid)
        return result

    draw.dtype = logits_dtype
    try:
        yield draw
    finally:
        runtime.request_shutdown()
        pk.wait()
        runtime.stop()
        pk.finalize()


@pytest.mark.parametrize("settings", [
    {"temperature": 0},
    {"temperature": 1e-100},
    {"temperature": 1e-100, "top_k": 3},
    {"temperature": 1e-100, "top_p": .95},
    {"temperature": 1e-100, "top_k": 3, "top_p": .95},
    {"temperature": 0, "top_k": 3, "top_p": 1e-100,
     "logit_bias": {TOKEN_IDS[1]: .3984375}},
])
def test_greedy(sample, settings):
    assert sample(settings, range(8)) == [0] * 8


def test_topk_one_and_seed(sample):
    assert sample({"temperature": 1, "top_k": 1}, range(8)) == [0] * 8
    assert sample({"temperature": 1}, [17]) == sample({"temperature": 1}, [17])


@pytest.mark.parametrize("settings", [
    {"temperature": 1},
    {"temperature": .5},
    {"temperature": 1, "top_k": 3},
    {"temperature": 1, "top_p": .75},
    {"temperature": 1, "top_k": 3, "top_p": .75},
    {"temperature": 1, "top_k": 2, "top_p": .5},
    {"temperature": .8, "top_k": 3, "top_p": .9,
     "logit_bias": {TOKEN_IDS[1]: 2.}},
])
def test_sampling_distribution(sample, settings):
    scores = torch.tensor(LOGITS[:REAL_VOCAB], dtype=sample.dtype).float()
    for token, bias in settings.get("logit_bias", {}).items():
        scores[token] += bias
    scores /= settings["temperature"]
    probabilities = torch.softmax(scores, 0)
    keep = torch.ones(REAL_VOCAB, dtype=torch.bool)
    if settings.get("top_k", 0):
        boundary = probabilities.topk(settings["top_k"]).values[-1]
        keep &= probabilities >= boundary
    if settings.get("top_p", 1) < 1:
        ordered = probabilities.sort(descending=True).values
        boundary = ordered[(ordered.cumsum(0) >= settings["top_p"]).nonzero()[0, 0]]
        keep &= probabilities >= boundary
    expected = probabilities.masked_fill(~keep, 0)
    expected /= expected.sum()

    draws = sample(settings)
    counts = Counter(draws)
    assert set(counts) <= set(range(REAL_VOCAB))
    for token, probability in enumerate(expected.tolist()):
        actual = counts[token] / len(draws)
        tolerance = 5 * (probability * (1 - probability) / len(draws)) ** .5 + .01
        assert abs(actual - probability) < tolerance, (settings, token, actual, probability)


def test_prompt_penalties(sample):
    assert sample({"temperature": 0, "repetition_penalty": 2}, [1], [0], 1) == [TOKEN_IDS[1]]
    assert sample({"temperature": 0, "frequency_penalty": 2,
                   "presence_penalty": 2}, [1], [0], 1) == [0]
    assert sample({"temperature": 0, "frequency_penalty": 2}, [1], [0], 1,
                  max_new_tokens=2) == [TOKEN_IDS[1]]
    assert sample({"temperature": 0, "repetition_penalty": 2,
                   "logit_bias": {TOKEN_IDS[1]: 3}}, [1], [0], 1) == [TOKEN_IDS[1]]


@pytest.mark.parametrize("values", [LOGITS[TOKEN_IDS], [4., 3.75, -.5, -1.]],
                         ids=["negative", "mixed-sign"])
def test_penalties_use_fresh_logits_each_step(sample, values):
    settings = dict(temperature=0, repetition_penalty=2,
                    frequency_penalty=.5, presence_penalty=.7,
                    logit_bias={TOKEN_IDS[1]: .3})
    generated = []
    base = torch.tensor(values, dtype=sample.dtype).float()
    for _ in range(4):
        scores = base.clone()
        scores[1] += .3
        for j, token in enumerate(TOKEN_IDS):
            if token in [0] + generated:
                scores[j] *= 2 if scores[j] <= 0 else .5
            count = generated.count(token)
            scores[j] -= .5 * count
            scores[j] -= .7 * bool(count)
        generated.append(TOKEN_IDS[int(scores.argmax())])
    logits = LOGITS.copy()
    logits[TOKEN_IDS] = values
    assert sample(settings, range(64), [0], 1, max_new_tokens=4,
                  logits_values=logits, return_sequences=True) == [generated] * 64


@pytest.mark.parametrize("top_k", [0, 3])
def test_extreme_top_p_and_seed_reproducibility(sample, top_k):
    assert sample({"temperature": .8, "top_k": top_k, "top_p": 1e-100},
                  range(8)) == [0] * 8
    settings = {"temperature": .8, "top_k": 3, "top_p": .9}
    seeds = range(64)
    assert sample(settings, seeds) == sample(settings, seeds)


@pytest.mark.parametrize("settings", [
    {"temperature": .8, "top_k": 32},
    {"temperature": .8, "top_k": 2048},
    {"temperature": .8, "top_p": .25},
    {"temperature": .8, "top_p": .95},
    {"temperature": .8, "top_k": 32, "top_p": .95},
])
def test_diffuse_filtering(sample, settings):
    generator = torch.Generator().manual_seed(5301)
    logits = torch.randn(REAL_VOCAB, generator=generator).mul(2)
    scores = logits.to(sample.dtype).double()
    order = scores.argsort(descending=True, stable=True)
    weights = (scores[order] / settings["temperature"]).softmax(0)
    count = settings.get("top_k", REAL_VOCAB)
    if settings.get("top_p", 1) < 1:
        # The boundary token belongs to the nucleus. Ties keep token-ID order.
        nucleus = int((weights.cumsum(0) < settings["top_p"]).sum()) + 1
        count = min(count, nucleus)
    allowed = set(order[:count].tolist())
    draws = sample(settings, range(128), logits_values=logits)
    assert set(draws) <= allowed


@pytest.mark.parametrize("settings,limit", [
    ({"temperature": .8, "top_k": 16}, 16),
    ({"temperature": .8, "top_p": .25}, (REAL_VOCAB + 3) // 4),
    ({"temperature": .8, "top_k": 16, "top_p": .25}, 16),
])
def test_uniform_boundary_ties(sample, settings, limit):
    draws = sample(settings, range(128), logits_values=torch.zeros(REAL_VOCAB))
    assert all(0 <= token < limit for token in draws)
    if limit == 16:
        counts = Counter(draws)
        for token in range(limit):
            assert abs(counts[token] / len(draws) - 1 / limit) < .1


@pytest.mark.parametrize("temperature", [1e-6, .8])
def test_temperature_boundary_distribution(sample, temperature):
    # The smallest non-greedy temperature still needs a nontrivial draw.
    logits = torch.full((REAL_VOCAB,), -30 * temperature)
    logits[TOKEN_IDS] = torch.tensor([0., -1., -2., -3.]) * temperature
    scores = logits[TOKEN_IDS].to(sample.dtype).double()
    probabilities = (scores / temperature).softmax(0).tolist()
    draws = sample({"temperature": temperature}, logits_values=logits)
    counts = Counter(draws)
    assert set(counts) <= set(TOKEN_IDS)
    for token, probability in zip(TOKEN_IDS, probabilities):
        actual = counts[token] / len(draws)
        tolerance = 5 * (probability * (1 - probability) / len(draws)) ** .5 + .01
        assert abs(actual - probability) < tolerance, (token, actual, probability)
