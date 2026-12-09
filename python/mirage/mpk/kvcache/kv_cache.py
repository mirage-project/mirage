"""The KV cache: one pool of [max_num_pages, block_bytes].

A page id names one block. The group that owns the block keeps one page for
each of its members (a stream on a layer) inside it, at a fixed offset.
"""

import os
from dataclasses import dataclass
from math import prod
from typing import Optional, Tuple

import torch

from .kv_stream import KVStream, FlatStream, _itemsize

# Tokens per KV tile of the windowed attention kernel; must match
# MPK_KV_WINDOW_TILE in runtime_header.h.
KV_WINDOW_TILE = 64


def format_bytes(nbytes: int) -> str:
    for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if nbytes >= scale:
            return f"{nbytes / scale:.2f} {unit}"
    return f"{nbytes} B"


def resolve_max_tokens_per_request(max_tokens_per_request: Optional[int],
                                   max_num_batched_tokens: int) -> int:
    if max_tokens_per_request is None:
        env = os.environ.get("MPK_MAX_TOKENS_PER_REQUEST")
        max_tokens_per_request = int(env) if env else max_num_batched_tokens
    assert 1 <= max_tokens_per_request <= max_num_batched_tokens
    return max_tokens_per_request


def pages_per_request(block_size: int, window_size: int, max_seq_length: int,
                      max_tokens_per_request: int = 1) -> int:
    """Most pages one request holds in a group at once.

    Pages are allocated up to a step's last token and recycled below its
    first, which trails the last by up to max_tokens_per_request.
    """
    worst = 0
    for boundary in range(0, max_seq_length, block_size):
        for pos in (boundary,
                    min(boundary + block_size - 1, max_seq_length - 1)):
            span = pos // block_size + 1
            freed = 0
            if window_size > 0:
                step = max(pos + 1 - max_tokens_per_request, 0)
                live_from = max(step - window_size + 1, 0)
                freed = live_from // KV_WINDOW_TILE * KV_WINDOW_TILE // block_size
            worst = max(worst, span - freed)
    return worst


def slot_capacity(block_size: int, max_seq_length: int,
                  max_tokens_per_request: int = 1) -> int:
    """Page-table entries a batch slot owns in a group.

    Slot i keeps absolute page p at entry i * capacity + p. Rounded up to 4
    entries so each region is 16-byte aligned.
    """
    last_token = max(max_seq_length,
                     max_seq_length - 2 + max_tokens_per_request)
    pages = -(-last_token // block_size)
    return -(-pages // 4) * 4


@dataclass
class KVCache:

    @dataclass(frozen=True)
    class Member:
        stream_name: str
        layer_id: int
        entries_per_page: int
        page_bytes: int
        offset: int  # bytes from the start of the block

    @dataclass
    class Group:
        group_id: int
        members: Tuple["KVCache.Member", ...]
        block_size: int  # tokens per page
        window_size: int = 0

        @property
        def stream_name(self) -> str:
            return "+".join(dict.fromkeys(m.stream_name for m in self.members))

        @property
        def used_bytes(self) -> int:
            return sum(m.page_bytes for m in self.members)

    block_bytes: int
    groups: Tuple["KVCache.Group", ...]
    max_num_pages: Optional[int] = None
    flat_streams: Tuple[FlatStream, ...] = ()
    _layouts: Optional[dict] = None
    _declared: Tuple[KVStream, ...] = ()
    _pool: Optional[torch.Tensor] = None
    _views: Optional[dict] = None
    _flat: Optional[torch.Tensor] = None
    _flat_views: Optional[dict] = None

    @property
    def flat_bytes(self) -> int:
        return sum(st.nbytes for st in self.flat_streams)

    def pages_for_budget(self, budget_bytes: int) -> int:
        return (budget_bytes - self.flat_bytes) // self.block_bytes

    def budget_bytes(self, num_pages: int) -> int:
        return num_pages * self.block_bytes + self.flat_bytes

    def pages_needed(self, max_num_batched_requests: int, max_seq_length: int,
                     max_tokens_per_request: int = 1) -> int:
        return max_num_batched_requests * sum(
            pages_per_request(g.block_size, g.window_size, max_seq_length,
                              max_tokens_per_request)
            for g in self.groups)

    def build_meta_tensors(self, *, max_seq_length: int,
                           max_num_batched_requests: int = 1,
                           max_tokens_per_request: int = 1,
                           dtype=torch.int32, device: str = "cuda"):
        """Page-table buffers per group, for PersistentKernel's meta_tensors."""
        out = {}
        for g_id, g in enumerate(self.groups):
            span = max_num_batched_requests * slot_capacity(
                g.block_size, max_seq_length, max_tokens_per_request)
            out[f"paged_kv_indptr_buffer_{g_id}"] = torch.zeros(
                max_num_batched_requests + 1, dtype=dtype, device=device)
            out[f"paged_kv_indices_buffer_{g_id}"] = torch.zeros(
                span, dtype=dtype, device=device)
            for name in ("last_page_len", "num_pages", "first_page"):
                out[f"paged_kv_{name}_buffer_{g_id}"] = torch.zeros(
                    max_num_batched_requests, dtype=dtype, device=device)
        return out

    def describe(self) -> str:
        lines = [f"KV block: {format_bytes(self.block_bytes)}, "
                 f"{len(self.groups)} group(s)"]
        for g in self.groups:
            window = f", window {g.window_size}" if g.window_size else ""
            lines.append(
                f"  group {g.group_id} '{g.stream_name}': {g.block_size} "
                f"tokens/page, {len(g.members)} member(s), fill "
                f"{100 * g.used_bytes / self.block_bytes:.1f}%{window}")
        for st in self.flat_streams:
            lines.append(f"  unpaged '{st.name}': {len(st.layers)} layer(s), "
                         f"{format_bytes(st.nbytes)}")
        return "\n".join(lines)

    def _layer_info(self, layer_id: int) -> Tuple[int, int]:
        """(group_id, member index) of a layer that carries one cache."""
        (hit,) = [(g.group_id, i) for g in self.groups
                  for i, m in enumerate(g.members) if m.layer_id == layer_id]
        return hit

    def _group_of(self, stream: KVStream, layer_id: int) -> Tuple[int, int]:
        return next((g.group_id, i) for g in self.groups
                    for i, m in enumerate(g.members)
                    if m.stream_name == stream.name and m.layer_id == layer_id)

    def _materialize(self, device: str = "cuda"):
        self._pool, self._views = self._allocate_pool(device)
        self._flat, self._flat_views = self._allocate_flat(device)
        return self

    def zero_(self):
        self._pool.zero_()
        self._flat.zero_()
        return self

    def stacked_views(self, group_id: int):
        """{component: (members, pages, entries, *entry shape)}, for eager
        code indexing cache[layer, page, pos]. Needs members of one stream at
        equal, back-to-back pages."""
        ms = self.groups[group_id].members
        page = ms[0].page_bytes
        assert all(m.page_bytes == page and m.offset == i * page
                   for i, m in enumerate(ms))
        out = {}
        for cname, view in self._views[group_id][0].items():
            out[cname] = view.as_strided(
                (len(ms),) + tuple(view.shape),
                (page // view.element_size(),) + tuple(view.stride()))
        return out

    def attach(self, mpk, layer_id: int, prefix: str = "layer"):
        """The cache inputs of layer `layer_id`, as keyword arguments:

            mpk.paged_attention_layer(..., **kv.attach(mpk, i))

        A layer with several streams gets each one's keys prefixed by its
        name.
        """
        streams = [st for st in self._declared if layer_id in st.layers]
        out = {}
        for st in streams:
            key = (lambda s: s) if len(streams) == 1 else \
                (lambda s, n=st.name: f"{n}_{s}")
            if st.paged:
                group_id, member = self._group_of(st, layer_id)
                views = self._views[group_id][member]
            else:
                group_id, views = None, self._flat_views[(st.name, layer_id)]
            out[key("group_id")] = group_id
            if st.window:
                out[key("window_size")] = st.window
            for name, _, _ in st.components:
                label = f"{prefix}_{layer_id}_{key(name)}_cache"
                out[key(f"{name}_cache")] = mpk.attach_input(
                    torch_tensor=views[name], name=label)
        return out

    def _allocate_pool(self, device):
        """The pool, and views[group_id][member][component] shaped
        (max_num_pages, entries_per_page, *entry_shape) with page stride
        block_bytes. Components sit back to back inside a member page."""
        pool = torch.zeros(self.max_num_pages, self.block_bytes,
                           dtype=torch.uint8, device=device)
        views = {}
        for g in self.groups:
            per_member = []
            for m in g.members:
                offset, comps = m.offset, {}
                for cname, shape, dtype in self._layouts[m.stream_name]:
                    n = m.entries_per_page * prod(shape)
                    start = offset // _itemsize(dtype)
                    comps[cname] = pool.view(dtype)[:, start:start + n].view(
                        self.max_num_pages, m.entries_per_page, *shape)
                    offset += n * _itemsize(dtype)
                per_member.append(comps)
            views[g.group_id] = per_member
        return pool, views

    def _allocate_flat(self, device):
        """views[(stream, layer)][component] shaped (capacity, *entry_shape),
        all in one allocation."""
        buf = torch.zeros(self.flat_bytes, dtype=torch.uint8, device=device)
        views, offset = {}, 0
        for st in self.flat_streams:
            for layer_id in st.layers:
                comps = {}
                for cname, shape, dtype in st.components:
                    n = st.capacity * prod(shape)
                    start = offset // _itemsize(dtype)
                    comps[cname] = buf.view(dtype)[start:start + n].view(
                        st.capacity, *shape)
                    offset += n * _itemsize(dtype)
                views[(st.name, layer_id)] = comps
        return buf, views
