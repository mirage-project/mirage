import pytest
import torch

from mirage.mpk.kvcache import (KVEventLog, KVMode, KVSpec, KVStream,
                                build_kv_cache, pages_per_request,
                                plan_kv_groups)
from mirage.mpk.kvcache.kv_planner import BOUNDED_BLOCK_SIZE, _request_waste


class _StubMPK:
    def __init__(self):
        self.attached = {}
        self.meta_tensors = {}

    def attach_input(self, torch_tensor, name):
        assert name not in self.attached
        self.attached[name] = torch_tensor
        return torch_tensor


def _kv(heads=8, dim=64):
    return [("k", (heads, dim), torch.bfloat16),
            ("v", (heads, dim), torch.bfloat16)]


def _gpt_oss_streams():
    return [KVStream("sliding_attention", layers=tuple(range(0, 24, 2)),
                     components=_kv(), window=128),
            KVStream("full_attention", layers=tuple(range(1, 24, 2)),
                     components=_kv())]


def _dsv4_specs():
    return [
        KVSpec("swa", per_entry_bytes=585, layer_ids=tuple(range(43)),
               window_size=128),
        KVSpec("c4", per_entry_bytes=585, layer_ids=tuple(range(0, 21)),
               compress_ratio=4),
        KVSpec("c128", per_entry_bytes=584, layer_ids=tuple(range(21, 41)),
               compress_ratio=128),
        KVSpec("idx", per_entry_bytes=135, layer_ids=tuple(range(0, 21)),
               compress_ratio=4),
    ]


def _plan(streams, pages=8, **kw):
    return build_kv_cache(streams, max_num_pages=pages, device="cpu",
                          verbose=False, **kw)


def _full_groups(plan):
    return [g for g in plan.groups
            if not g.window_size and g.block_size < BOUNDED_BLOCK_SIZE]


# planning

def test_gpt_oss_is_two_full_groups():
    plan = _plan(_gpt_oss_streams(), block_size=64)
    assert len(plan.groups) == 2
    assert plan.block_bytes == 12 * 64 * 2 * 8 * 64 * 2
    for g in plan.groups:
        assert len(g.members) == 12 and g.used_bytes == plan.block_bytes
        assert g.block_size == 64


def test_coarse_caches_share_one_page_table():
    plan = plan_kv_groups(_dsv4_specs(), block_size=64)
    group_of = {}
    for g in plan.groups:
        for m in g.members:
            group_of.setdefault(m.stream_name, set()).add(g.group_id)
            assert m.offset % 16 == 0
            assert m.offset + m.page_bytes <= plan.block_bytes
    assert group_of["c4"] == group_of["c128"] == group_of["idx"]
    assert len(group_of["c4"]) == 1
    g = plan.groups[next(iter(group_of["c4"]))]
    ents = {m.stream_name: m.entries_per_page for m in g.members}
    assert ents["c4"] * 4 == ents["c128"] * 128 == g.block_size
    assert not group_of["swa"] & group_of["c4"]


def test_full_caches_set_the_block_and_fill_it():
    plan = plan_kv_groups(_dsv4_specs(), block_size=64)
    larger = plan_kv_groups(_dsv4_specs(), block_size=64,
                            block_bytes=4 * plan.block_bytes)
    (full,) = _full_groups(plan)
    assert full.block_size == 128 and full.used_bytes == plan.block_bytes
    assert _request_waste(plan) < _request_waste(larger)


def test_least_waste_splits_a_large_state_class():
    # Kimi-Linear: 20 KDA states of 2.07 MiB, 7 MLA layers.
    mla_layers = (3, 7, 11, 15, 19, 23, 26)
    kda_layers = tuple(i for i in range(27) if i not in mla_layers)
    specs = [KVSpec("kda", per_entry_bytes=2170880, layer_ids=kda_layers,
                    bounded=True),
             KVSpec("mla", per_entry_bytes=1152, layer_ids=mla_layers)]
    plan = plan_kv_groups(specs, block_size=64)
    one_state = plan_kv_groups(specs, block_size=64,
                               block_bytes=5 * 7 * 64 * 1152)
    (mla,) = _full_groups(plan)
    assert mla.block_size == 1088 and mla.used_bytes == plan.block_bytes
    kda = [g for g in plan.groups if g.stream_name == "kda"]
    assert [len(g.members) for g in kda] == [4] * 5
    assert sorted(m.layer_id for g in kda for m in g.members) == \
        list(kda_layers)
    assert len(one_state.groups) == 21
    assert _request_waste(plan) < _request_waste(one_state)


def test_window_class_larger_than_the_full_class():
    # Gemma-3: 52 window layers of 1024 tokens, 10 full layers.
    loc = tuple(i for i in range(62) if i % 6 != 5)
    glob = tuple(i for i in range(62) if i % 6 == 5)
    specs = [KVSpec("local", per_entry_bytes=8192, layer_ids=loc,
                    window_size=1024),
             KVSpec("global", per_entry_bytes=8192, layer_ids=glob)]
    plan = plan_kv_groups(specs, block_size=64)
    one_group = plan_kv_groups(specs, block_size=64,
                               block_bytes=6 * 10 * 64 * 8192)
    (full,) = _full_groups(plan)
    assert full.block_size == 64
    assert _request_waste(plan) < 0.5 * _request_waste(one_group)


def test_state_class_packs_by_layer():
    specs = [KVSpec("state", per_entry_bytes=1 << 20,
                    layer_ids=tuple(range(0, 24, 2)), bounded=True),
             KVSpec("swa", per_entry_bytes=2048,
                    layer_ids=tuple(range(1, 17, 2)), window_size=4096),
             KVSpec("full", per_entry_bytes=2048, layer_ids=(17, 19, 21, 23))]
    plan = plan_kv_groups(specs, block_size=64, block_bytes=8 << 20)
    states = [g for g in plan.groups if g.stream_name == "state"]
    assert len(states) == 2
    assert sorted(m.layer_id for g in states for m in g.members) == \
        list(range(0, 24, 2))
    for g in plan.groups:
        assert g.used_bytes <= plan.block_bytes


def test_block_bytes_override():
    plan = plan_kv_groups(_dsv4_specs(), block_size=64, block_bytes=1 << 20)
    assert plan.block_bytes == 1 << 20
    for g in plan.groups:
        assert g.used_bytes <= plan.block_bytes
    small = plan_kv_groups(_dsv4_specs(), block_size=64, block_bytes=20000)
    assert all(g.used_bytes <= small.block_bytes for g in small.groups)


def test_bounded_is_one_page_per_request():
    specs = [KVSpec("state", per_entry_bytes=8192, layer_ids=(0,),
                    bounded=True),
             KVSpec("attn", per_entry_bytes=2048, layer_ids=(1,))]
    plan = plan_kv_groups(specs, block_size=64)
    (g,) = [g for g in plan.groups if g.stream_name == "state"]
    for n in (1, 64, 65, 131072):
        assert pages_per_request(g.block_size, g.window_size, n) == 1


# lifetime classes

def test_streams_of_one_lifetime_class_share_a_group():
    kv = [("kv", (576,), torch.bfloat16)]
    dsv3 = [KVStream("attention", layers=tuple(range(61)), components=kv),
            KVStream("mtp", layers=(61,), components=kv)]
    plan = _plan(dsv3, block_size=64)
    assert len(plan.groups) == 1 and len(plan.groups[0].members) == 62
    assert plan.attach(_StubMPK(), 61)["group_id"] == 0

    mixed = [KVStream("a", layers=(0,), components=_kv()),
             KVStream("b", layers=(1,), components=_kv(4, 64)),
             KVStream("w", layers=(2,), components=_kv(), window=128)]
    groups = {m.stream_name: g.group_id for g in _plan(mixed).groups
              for m in g.members}
    assert groups["a"] == groups["b"] != groups["w"]


# pool and views

def test_views_are_disjoint_and_strided_by_the_block():
    plan = _plan(_gpt_oss_streams(), pages=4, block_size=64)
    by_group = {}
    stub = _StubMPK()
    for layer in range(24):
        got = plan.attach(stub, layer)
        for key in ("k_cache", "v_cache"):
            assert got[key].stride(0) == plan.block_bytes // 2
            by_group.setdefault(got["group_id"], []).append(got[key])
    for views in by_group.values():
        for i, v in enumerate(views):
            v.fill_(i + 1)
        for i, v in enumerate(views):
            assert torch.all(v == i + 1)
        assert torch.all(plan._pool.view(torch.bfloat16) != 0)


def test_attach_returns_every_cache_of_a_multi_cache_layer():
    streams = [
        KVStream("swa", layers=(0, 1), window=128, components=_kv()),
        KVStream("c4", layers=(0, 1), compress_ratio=4,
                 components=[("kv", (576,), torch.bfloat16)]),
        KVStream("indexer", layers=(0, 1), compress_ratio=4,
                 components=[("kv", (132,), torch.uint8)]),
    ]
    got = _plan(streams, block_size=256).attach(_StubMPK(), 0)
    assert {"swa_k_cache", "swa_v_cache", "c4_kv_cache", "indexer_kv_cache",
            "swa_group_id", "c4_group_id", "indexer_group_id",
            "swa_window_size"} <= set(got)
    assert got["swa_group_id"] not in (got["c4_group_id"],
                                       got["indexer_group_id"])


def test_stacked_views_alias_the_attached_caches():
    plan = _plan([KVStream("attention", layers=tuple(range(4)),
                           components=_kv())], pages=3, block_size=64)
    stacked = plan.stacked_views(0)
    for layer in range(4):
        got = plan.attach(_StubMPK(), layer)
        for c in ("k", "v"):
            a, b = stacked[c][layer], got[f"{c}_cache"]
            assert a.data_ptr() == b.data_ptr() and a.stride() == b.stride()
    stacked["k"][2, 1, 5].fill_(7)
    assert torch.all(plan.attach(_StubMPK(), 2)["k_cache"][1, 5] == 7)


# unpaged streams

def _flat(name, layers, heads=4):
    return KVStream(name, layers=layers, components=_kv(heads, 128),
                    kind=KVMode.FLAT)


def test_all_flat_model_has_no_groups():
    plan = build_kv_cache([_flat("local", (0, 1, 3)),
                           _flat("global", (2,), heads=8)],
                          kv_budget="64MiB", max_seq_length=256,
                          device="cpu", verbose=False)
    assert plan.groups == () and plan.block_bytes == 0
    got = plan.attach(_StubMPK(), 2)
    assert got["group_id"] is None
    assert tuple(got["k_cache"].shape) == (256, 8, 128)
    k0 = plan.attach(_StubMPK(), 0)["k_cache"]
    assert k0.data_ptr() != plan.attach(_StubMPK(), 1)["k_cache"].data_ptr()


def test_flat_draft_beside_a_paged_target():
    target = [KVStream("attention", layers=tuple(range(4)), components=_kv())]
    draft = [KVStream("draft", layers=(4, 5), components=_kv(),
                      kind=KVMode.FLAT)]
    alone = _plan(target, block_size=64, max_seq_length=256)
    both = _plan(target + draft, block_size=64, max_seq_length=256)
    assert both.block_bytes == alone.block_bytes
    assert len(both.groups) == 1
    assert both.flat_bytes == 2 * 256 * 2048
    assert both.attach(_StubMPK(), 4)["group_id"] is None
    assert both.attach(_StubMPK(), 0)["group_id"] == 0


# sizing

def test_pages_per_request():
    assert pages_per_request(64, 0, 512) == 8
    assert pages_per_request(64, 128, 512) == 3
    assert pages_per_request(64, 128, 8192) == 3
    assert pages_per_request(64, 128, 512, max_tokens_per_request=8) == 4
    assert pages_per_request(64, 4096, 512) == 8


def test_budget_sizes_the_pool_in_blocks():
    probe = _plan(_gpt_oss_streams(), block_size=64)
    plan = build_kv_cache(_gpt_oss_streams(), block_size=64,
                          kv_budget=20 * probe.block_bytes + 1,
                          max_seq_length=512, device="cpu", verbose=False)
    assert plan.max_num_pages == 20
    with pytest.raises(ValueError):
        build_kv_cache(_gpt_oss_streams(), block_size=64, max_num_pages=2,
                       max_seq_length=512, device="cpu", verbose=False)


def test_meta_tensors_give_every_slot_a_fixed_region():
    plan = _plan(_gpt_oss_streams())
    # 512 tokens / 64 per page = 8 entries per slot; 513 rounds up to 12
    for seq, cap in ((512, 8), (513, 12)):
        meta = plan.build_meta_tensors(max_seq_length=seq,
                                       max_num_batched_requests=3,
                                       device="cpu")
        for g in range(len(plan.groups)):
            assert meta[f"paged_kv_indptr_buffer_{g}"].shape == (4,)
            assert meta[f"paged_kv_num_pages_buffer_{g}"].shape == (3,)
            assert meta[f"paged_kv_first_page_buffer_{g}"].shape == (3,)
            assert meta[f"paged_kv_indices_buffer_{g}"].shape == (3 * cap,)


# event log

def _log(events):
    log = torch.zeros(4 * len(events) + 8, dtype=torch.int32)
    log[0] = len(events)
    for i, e in enumerate(events):
        log[4 * i + 1:4 * i + 5] = torch.tensor(e)
    return log


def test_event_log_replay():
    pk = _StubMPK()
    ev = KVEventLog(pk, _plan(_gpt_oss_streams()), capacity=64, device="cpu")
    assert pk.meta_tensors["kv_event_log"] is ev.log
    ok = KVEventLog.replay(
        _log([(1, 0, 1, 7), (3, -1, -1, -1), (4, -1, 1, 0), (2, 0, 0, 7)]),
        num_groups=1)
    assert ok == {"iterations": 1, "compactions": 1,
                  "per_group": [{"allocs": 1, "frees": 1}]}


@pytest.mark.parametrize("log", [
    _log([(1, 0, 0, 7)]),                                  # leak
    _log([(1, 0, 0, 7), (1, 1, 0, 7)]),                    # two groups, one page
    _log([(1, 0, 0, 7), (2, 0, 1, 7)]),                    # wrong slot frees
    _log([(1, 0, 0, 7), (1, 0, 1, 8), (4, -1, 1, 0)]),     # move into a full slot
    _log([(1, 0, 1, 7), (4, -1, 1, 0), (2, 0, 1, 7)]),     # free from old slot
    _log([(1, 0, 0, 7), (2, 0, 0, 7), (2, 0, 0, 7)]),      # double free
    _log([(3, -1, -1, -1)] * 2)[:9],                       # log overflowed
])
def test_event_log_replay_rejects(log):
    with pytest.raises(AssertionError):
        KVEventLog.replay(log, num_groups=2)


def test_every_registered_builder_declares_its_kv_streams():
    import mirage.mpk.models  # noqa: F401
    from mirage.mpk.model_registry import _MODEL_BUILDERS
    from mirage.mpk.models.graph_builder import GraphBuilder

    assert _MODEL_BUILDERS
    assert not [cls.__name__ for cls in _MODEL_BUILDERS.values()
                if cls.kv_streams is GraphBuilder.kv_streams]
