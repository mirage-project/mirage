from functools import reduce
from math import gcd, prod
from typing import Optional

import torch

from .kv_stream import KVSpec, _itemsize
from .kv_cache import (format_bytes, KVCache, pages_per_request,
                       resolve_max_tokens_per_request)

# block_size of a bounded group: more tokens than any request holds, so every
# request gets exactly one page.
BOUNDED_BLOCK_SIZE = 1 << 24

# Member pages start on this boundary inside a block.
MEMBER_ALIGN = 16


def build_kv_cache(streams, *,
                   kv_budget=None,
                   max_num_pages: Optional[int] = None,
                   max_seq_length: Optional[int] = None,
                   max_num_batched_requests: int = 1,
                   max_num_batched_tokens: int = 1,
                   max_tokens_per_request: Optional[int] = None,
                   device: str = "cuda",
                   verbose: bool = True,
                   **plan_kwargs) -> KVCache:
    """Plan the KV cache for `streams` and allocate it.

    Give one of kv_budget (bytes, or a string such as "24GiB") or
    max_num_pages. Layers get their caches through attach().
    """
    streams = list(streams)
    names = [st.name for st in streams]
    assert len(set(names)) == len(names), f"duplicate stream names {names}"
    flat = [st for st in streams if not st.paged]
    paged = [st for st in streams if st.paged]
    if flat:
        assert max_seq_length is not None, "unpaged streams need max_seq_length"
        assert max_num_batched_requests == 1, \
            "unpaged streams hold a single request"

    mtpr = resolve_max_tokens_per_request(max_tokens_per_request,
                                          max_num_batched_tokens)
    if paged:
        plan = plan_kv_groups([st._spec() for st in paged],
                              max_tokens_per_request=mtpr, **plan_kwargs)
    else:
        plan = KVCache(block_bytes=0, groups=())
    plan._layouts = {st.name: list(st.components) for st in paged}
    plan.flat_streams = tuple(st._flat(max_seq_length) for st in flat)
    plan._declared = tuple(streams)

    if max_num_pages is None:
        assert kv_budget is not None, "give kv_budget or max_num_pages"
        max_num_pages = (plan.pages_for_budget(resolve_kv_budget(kv_budget))
                         if plan.groups else 1)
    if max_seq_length is not None:
        floor = plan.pages_needed(1, max_seq_length, mtpr)
        if max_num_pages < floor:
            raise ValueError(
                f"KV pool of {max_num_pages} pages is smaller than the "
                f"{floor} one {max_seq_length}-token request needs")
    plan.max_num_pages = max(max_num_pages, 1)
    if verbose:
        print(plan.describe())
        print(f"KV pool: {plan.max_num_pages} pages, "
              f"{format_bytes(plan.budget_bytes(plan.max_num_pages))}")
    return plan._materialize(device)


def default_kv_tile(target_cc: Optional[int] = None) -> int:
    if target_cc is None:
        major, minor = torch.cuda.get_device_capability()
        target_cc = major * 10 + minor
    return 64 if target_cc >= 90 else 128


def resolve_kv_budget(spec) -> int:
    """Bytes from an int or a string such as "24GiB" or "512MB"."""
    if isinstance(spec, int):
        return spec
    units = {"KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4,
             "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4,
             "B": 1}
    text = str(spec).strip()
    for suffix in sorted(units, key=len, reverse=True):
        if text.upper().endswith(suffix):
            return int(float(text[:-len(suffix)]) * units[suffix])
    raise ValueError(f"KV budget {spec!r} needs a unit, e.g. '24GiB'")


def _lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _block_fit(spec: KVSpec, block_size: int, tile: int):
    """(tokens, entries) per page for `spec` at `block_size`: whole kernel
    tiles, at least one."""
    if spec.bounded:
        return BOUNDED_BLOCK_SIZE, 1
    entries_per_tile = max(tile // spec.compress_ratio, 1)
    entries = block_size // spec.compress_ratio
    entries = max(entries - entries % entries_per_tile, entries_per_tile)
    return entries * spec.compress_ratio, entries


def _scaled_bytes(raw, f: int) -> int:
    return sum(_round_up(r * f, MEMBER_ALIGN) for r in raw)


def _max_scale(raw, block_bytes: int) -> int:
    """Largest f with every member page scaled by f fitting one block."""
    f = block_bytes // max(sum(raw), 1)
    while f > 0 and _scaled_bytes(raw, f) > block_bytes:
        f -= 1
    return f


def _token_unit(spec: KVSpec, tile: int) -> int:
    return spec.compress_ratio * max(tile // spec.compress_ratio, 1)


def _class_tokens(specs, block_size: int, tiles):
    """Tokens per page of each spec. Specs with the same lifetime (window,
    bounded) share one value, the least that is legal for all of them, so
    they can share page tables."""
    classes = {}
    for s in specs:
        classes.setdefault((s.window_size or 0, s.bounded), []).append(s)
    out = {}
    for (_, bounded), members in classes.items():
        native = {s.name: _block_fit(s, block_size, tiles[s.name])[0]
                  for s in members}
        if bounded or len(members) == 1:
            out.update(native)
            continue
        unit = reduce(_lcm, (_token_unit(s, tiles[s.name]) for s in members))
        common = _round_up(max(native.values()), unit)
        out.update({s.name: common for s in members})
    return out


def _pack_layers(units, block_bytes: int):
    """Pack units (lists of (member, bytes)) into blocks greedily, in order,
    splitting a unit larger than a block into its members."""
    groups, cur, used, split = [], [], 0, False
    for unit in units:
        pieces = ([unit] if sum(b for _, b in unit) <= block_bytes
                  else [[m] for m in unit])
        split = split or len(pieces) > 1
        for piece in pieces:
            nbytes = sum(b for _, b in piece)
            if cur and used + nbytes > block_bytes:
                groups.append(cur)
                cur, used = [], 0
            cur.extend(i for i, _ in piece)
            used += nbytes
    if cur:
        groups.append(cur)
    return groups, split


def plan_kv_groups(specs,
                   block_size: int = 64,
                   target_cc: Optional[int] = None,
                   block_bytes: Optional[int] = None,
                   max_tokens_per_request: int = 1) -> KVCache:
    """Group KVSpecs into page tables over one block-major pool.

    Specs with the same lifetime share one tokens-per-page value T. The block
    is block_bytes if given, else m times the full class's bytes at T, with
    the m of least _request_waste (then fewest groups). Each class is packed
    greedily by layer, and each group scales T up to fill the block.
    """
    specs = list(specs)
    order_of = {s.name: i for i, s in enumerate(specs)}
    tiles = {s.name: s.block_size_multiple_of or default_kv_tile(target_cc)
             for s in specs}

    def entries(s, tokens):
        return 1 if s.bounded else tokens // s.compress_ratio

    def page_bytes(s, tokens):
        return _round_up(entries(s, tokens) * s.per_entry_bytes, MEMBER_ALIGN)

    tokens_of = _class_tokens(specs, block_size, tiles)
    by_key = {}
    for s in specs:
        key = (tokens_of[s.name], s.window_size or 0, s.bounded)
        for layer in s.layer_ids:
            by_key.setdefault(key, []).append((layer, order_of[s.name], s))
    buckets = []
    for key in sorted(by_key, key=lambda k: min(m[0] for m in by_key[k])):
        members = sorted(by_key[key], key=lambda m: (m[0], m[1]))
        buckets.append({
            "key": key,
            "members": [(s, layer) for layer, _, s in members],
            "pages": [page_bytes(s, key[0]) for _, _, s in members],
            "raw": [entries(s, key[0]) * s.per_entry_bytes
                    for _, _, s in members],
        })
    largest_page = max(p for b in buckets for p in b["pages"])

    def build(B):
        groups = []
        for b in buckets:
            tokens, window, bounded = b["key"]
            by_layer = {}
            for i, (_, layer) in enumerate(b["members"]):
                by_layer.setdefault(layer, []).append((i, b["pages"][i]))
            runs, split = _pack_layers([by_layer[l] for l in sorted(by_layer)],
                                       B)
            if split:
                order = sorted(range(len(b["members"])),
                               key=lambda i: (order_of[b["members"][i][0].name],
                                              b["members"][i][1]))
                runs, _ = _pack_layers([[(i, b["pages"][i])] for i in order], B)
            for run in runs:
                f = 1 if bounded else max(
                    _max_scale([b["raw"][i] for i in run], B), 1)
                offset, members = 0, []
                for i in run:
                    s, layer = b["members"][i]
                    page = page_bytes(s, tokens * f)
                    members.append(KVCache.Member(
                        s.name, layer, entries(s, tokens * f), page, offset))
                    offset += page
                groups.append(KVCache.Group(
                    group_id=len(groups), members=tuple(members),
                    block_size=BOUNDED_BLOCK_SIZE if bounded else tokens * f,
                    window_size=window))
        return KVCache(block_bytes=B, groups=tuple(groups))

    full = [b for b in buckets if not b["key"][1] and not b["key"][2]]
    if block_bytes is not None:
        return build(max(_round_up(block_bytes, MEMBER_ALIGN), largest_page))
    if not full:
        return build(max(sum(b["pages"]) for b in buckets))

    (full,) = full
    S = max((sum(b["pages"]) for b in buckets if b is not full),
            default=sum(full["pages"]))
    m_hi = 1
    while _scaled_bytes(full["raw"], m_hi) < S:
        m_hi += 1
    candidates, best = [], None
    for m in range(1, m_hi + 1):
        B = _scaled_bytes(full["raw"], m)
        if B < largest_page:
            continue
        if best is not None and B / 2 > best:
            break
        plan = build(B)
        waste = _request_waste(plan, max_tokens_per_request)
        best = waste if best is None else min(best, waste)
        t_full = max(g.block_size for g in plan.groups
                     if not g.window_size and g.block_size < BOUNDED_BLOCK_SIZE)
        candidates.append((waste, len(plan.groups), -t_full, plan))
    if not candidates:
        return build(largest_page)
    return min(candidates, key=lambda c: c[:3])[3]


def _request_waste(plan: KVCache, max_tokens_per_request: int = 1) -> float:
    """Bytes a request reserves but leaves empty, whatever its length: the
    unused part of its window and state pages, plus half a page on average
    at the end of each full group."""
    B = plan.block_bytes
    waste = 0.0
    for g in plan.groups:
        if g.block_size >= BOUNDED_BLOCK_SIZE:
            waste += B - g.used_bytes
        elif g.window_size:
            span = 4 * (g.window_size + max_tokens_per_request) + 2 * g.block_size
            n = pages_per_request(g.block_size, g.window_size, span,
                                  max_tokens_per_request)
            waste += n * B - g.window_size * g.used_bytes / g.block_size
        else:
            waste += g.used_bytes / 2
    return waste


class KVEventLog:
    """Records the runtime page allocator and replays it to check it.

    Event i is log[4i+1 : 4i+5] = (type, group, slot, page); log[0] is the
    count. Types: 1 ALLOC, 2 FREE, 3 ITER, 4 MOVE (slot -> page holds the
    destination slot).
    """

    def __init__(self, pk, plan: KVCache, capacity: int = 65536,
                 device: str = "cuda"):
        self.num_groups = len(plan.groups)
        self.log = torch.zeros(capacity, dtype=torch.int32, device=device)
        pk.meta_tensors["kv_event_log"] = self.log

    def verify(self):
        return self.replay(self.log, self.num_groups)

    @staticmethod
    def replay(log: torch.Tensor, num_groups: int):
        events = log.cpu().tolist()
        count = events[0]
        assert 4 * count + 4 < len(events), "event log is full"
        owner = {}                       # page -> group
        held = {}                        # (group, slot) -> pages
        stats = [{"allocs": 0, "frees": 0} for _ in range(num_groups)]
        iterations = compactions = 0
        for i in range(count):
            etype, g, slot, page = events[4 * i + 1:4 * i + 5]
            if etype == 3:
                iterations += 1
            elif etype == 4:
                for gg in range(num_groups):
                    assert not held.get((gg, page)), \
                        f"event {i}: move into occupied slot {page}"
                    held[(gg, page)] = held.pop((gg, slot), set())
                compactions += 1
            elif etype == 1:
                assert page not in owner, f"event {i}: page {page} allocated twice"
                owner[page] = g
                held.setdefault((g, slot), set()).add(page)
                stats[g]["allocs"] += 1
            elif etype == 2:
                assert page in held.get((g, slot), ()), \
                    f"event {i}: slot {slot} frees page {page} it does not hold"
                held[(g, slot)].remove(page)
                del owner[page]
                stats[g]["frees"] += 1
        assert not owner, f"pages leaked: {sorted(owner)}"
        return {"iterations": iterations, "compactions": compactions,
                "per_group": stats}
