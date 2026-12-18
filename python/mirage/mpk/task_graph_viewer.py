"""Visualize an MPK task graph (task_graph_rank<N>.json) as a self-contained HTML page.

Usage:
    python -m mirage.mpk.task_graph_viewer task_graph_rank0.json -o graph.html

The page is self-contained and uses only the standard library. Nodes are tasks,
edges are task-to-task dependencies through MPK events, and clicking a node
shows its metadata.
"""

from __future__ import annotations

import argparse
import ast
import html
import json
from collections import defaultdict, deque
from pathlib import Path

INVALID_EVENT_ID = 0x7FFFFFFFFFFFFFFE
NVSHMEM_EVENT_TAG = 0x1E00000000000000

EVENT_TYPE_NAMES = {
    900: "EVENT_EMPTY",
    901: "EVENT_LAUNCH_TASKS",
    902: "EVENT_LAUNCH_MASSIVE_TASKS",
    903: "EVENT_LAUNCH_DEPENDENT_TASKS",
    910: "EVENT_END_OF_TASK_GRAPH",
    911: "EVENT_TERMINATION",
    999: "EVENT_INVALID",
}

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; color: #1f2328; background: #f6f8fa; }
  header { position: sticky; top: 0; z-index: 2; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; padding: 10px 14px; background: white; border-bottom: 1px solid #d0d7de; }
  h1 { margin: 0; font-size: 16px; }
  #stats { color: #57606a; font-size: 12px; white-space: nowrap; }
  #filter { min-width: 220px; margin-left: auto; padding: 5px 8px; font: inherit; }
  #wrap { display: flex; align-items: stretch; height: calc(100vh - 54px); }
  #canvas { flex: 1; overflow: auto; padding: 16px; }
  svg { display: block; min-width: 100%; min-height: 100%; }
  .edge { fill: none; stroke: #8c959f; stroke-width: 1; opacity: .4; }
  .edge:hover { stroke: #0969da; opacity: .9; stroke-width: 2; }
  .node rect { fill: #ddf4ff; stroke: #54aeff; stroke-width: 1.2; rx: 5; }
  .node:hover rect { fill: #fff8c5; stroke: #bf8700; }
  .node.first rect { stroke: #1a7f37; stroke-width: 2; }
  .node text { font-size: 11px; fill: #1f2328; pointer-events: none; }
  .node .meta { fill: #57606a; font-size: 10px; }
  aside { width: 360px; flex: 0 0 360px; overflow: auto; padding: 12px 14px; background: white; border-left: 1px solid #d0d7de; }
  aside h2 { font-size: 14px; margin-top: 4px; }
  #detail { white-space: pre-wrap; word-break: break-word; font-size: 11px; background: #f6f8fa; padding: 8px; border: 1px solid #d0d7de; border-radius: 4px; }
  #event-count { color: #57606a; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>MPK Task Graph</h1>
  <span id="stats"></span>
  <input id="filter" type="search" placeholder="Filter tasks by name / request / id">
</header>
<div id="wrap">
  <div id="canvas"><svg id="graph" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MPK task dependency graph"></svg></div>
  <aside>
    <h2>Selected task</h2>
    <pre id="detail">Click a task node to see its fields.</pre>
    <p id="event-count"></p>
  </aside>
</div>
<script type="application/json" id="graph-data">__DATA__</script>
<script>
(function () {
  var data = JSON.parse(document.getElementById('graph-data').textContent);
  var svg = document.getElementById('graph');
  var NS = 'http://www.w3.org/2000/svg';
  var NODE_W = 220;
  svg.setAttribute('width', data.width);
  svg.setAttribute('height', data.height);
  var byId = {};
  data.nodes.forEach(function (n) { byId[String(n.id)] = n; });
  var edgesGroup = document.createElementNS(NS, 'g');
  var nodesGroup = document.createElementNS(NS, 'g');
  svg.appendChild(edgesGroup);
  svg.appendChild(nodesGroup);

  data.edges.forEach(function (e) {
    var s = byId[String(e.source)];
    var t = byId[String(e.target)];
    if (!s || !t) return;
    var x1 = s.x + NODE_W, y1 = s.y + 24, x2 = t.x, y2 = t.y + 24;
    var path = document.createElementNS(NS, 'path');
    path.setAttribute('class', 'edge');
    path.setAttribute('d', 'M ' + x1 + ' ' + y1 + ' C ' + (x1 + 35) + ' ' + y1 + ' ' + (x2 - 35) + ' ' + y2 + ' ' + x2 + ' ' + y2);
    path.setAttribute('data-src', String(e.source));
    path.setAttribute('data-tgt', String(e.target));
    var title = document.createElementNS(NS, 'title');
    title.textContent = 'task ' + e.source + ' -> task ' + e.target + ' | events ' + e.events.join(', ');
    path.appendChild(title);
    edgesGroup.appendChild(path);
  });

  data.nodes.forEach(function (n) {
    var g = document.createElementNS(NS, 'g');
    g.setAttribute('class', 'node' + (n.is_first ? ' first' : ''));
    g.setAttribute('data-id', String(n.id));
    g.setAttribute('data-search', (String(n.id) + ' ' + n.type_name + ' ' + n.variant + ' ' + n.request_id).toLowerCase());
    var rect = document.createElementNS(NS, 'rect');
    rect.setAttribute('x', n.x); rect.setAttribute('y', n.y);
    rect.setAttribute('width', NODE_W); rect.setAttribute('height', 48);
    g.appendChild(rect);
    var name = n.type_name.replace(/^TASK_/, '');
    if (name.length > 28) name = name.slice(0, 27) + '...';
    var txt = document.createElementNS(NS, 'text');
    txt.setAttribute('x', n.x + 7); txt.setAttribute('y', n.y + 17);
    txt.textContent = (n.is_first ? '* ' : '') + name + '  #' + n.id;
    g.appendChild(txt);
    var meta = document.createElementNS(NS, 'text');
    meta.setAttribute('class', 'meta');
    meta.setAttribute('x', n.x + 7); meta.setAttribute('y', n.y + 34);
    meta.textContent = 'variant ' + n.variant + ' | request ' + n.request_id + ' | in ' + n.inputs + ' out ' + n.outputs;
    g.appendChild(meta);
    nodesGroup.appendChild(g);
  });

  document.getElementById('stats').textContent =
    data.stats.tasks + ' tasks, ' + data.stats.edges + ' dependency edges, ' + data.stats.events + ' events';

  var detail = document.getElementById('detail');
  svg.addEventListener('click', function (ev) {
    var g = ev.target.closest('g.node');
    if (!g) return;
    var n = byId[g.getAttribute('data-id')];
    detail.textContent = JSON.stringify(n, null, 2);
  });

  document.getElementById('event-count').textContent =
    data.events.length + ' event records (event id -> triggers/waits). ' +
    'Event ids are shown in node JSON and edge tooltips.';

  document.getElementById('filter').addEventListener('input', function () {
    var q = this.value.trim().toLowerCase();
    var visible = {};
    document.querySelectorAll('g.node').forEach(function (g) {
      var show = !q || g.getAttribute('data-search').indexOf(q) >= 0;
      g.style.display = show ? '' : 'none';
      if (show) visible[g.getAttribute('data-id')] = true;
    });
    document.querySelectorAll('path.edge').forEach(function (p) {
      p.style.display = visible[p.getAttribute('data-src')] && visible[p.getAttribute('data-tgt')] ? '' : 'none';
    });
  });
})();
</script>
</body>
</html>
"""


def load_task_type_names() -> dict[int, str]:
    """Read the profiler's task constant-name table without importing torch."""
    path = Path(__file__).with_name("profiler_persistent.py")
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "event_name_list" for t in node.targets
        ):
            try:
                names = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                return {}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
    return {}


def _event_index(event_id: int) -> int:
    return int(event_id) & 0xFFFFFFFF


def _event_name(event_type: int) -> str:
    return EVENT_TYPE_NAMES.get(int(event_type), "EVENT_" + str(event_type))


def _compute_levels(n: int, edges: list[dict]) -> list[int]:
    adj = [[] for _ in range(n)]
    indegree = [0] * n
    for e in edges:
        adj[e["source"]].append(e["target"])
        indegree[e["target"]] += 1
    level = [0] * n
    q = deque(i for i in range(n) if indegree[i] == 0)
    seen = 0
    while q:
        u = q.popleft()
        seen += 1
        for v in adj[u]:
            level[v] = max(level[v], level[u] + 1)
            indegree[v] -= 1
            if indegree[v] == 0:
                q.append(v)
    if seen < n:
        # A cyclic event graph has no topological ordering. Put unresolved
        # tasks one layer after the resolved ones instead of dropping them.
        after = (max(level) + 1) if level else 0
        for i in range(n):
            if indegree[i] > 0:
                level[i] = after
    return level


def build_graph(doc: dict, names: dict[int, str] | None = None) -> dict:
    """Convert one MPK task_graph JSON object into a small drawing model."""
    if names is None:
        names = load_task_type_names()
    tasks = doc.get("all_tasks") or []
    all_events = doc.get("all_events") or []
    first_tasks = doc.get("first_tasks") or []
    first_set = {int(x) for x in first_tasks if isinstance(x, int)}

    triggers: dict[int, list[int]] = defaultdict(list)
    waiters: dict[int, list[int]] = defaultdict(list)
    nodes = []
    for i, t in enumerate(tasks):
        task_type = int(t.get("task_type", -1))
        type_name = names.get(task_type, "TASK_" + str(task_type))
        trig = t.get("trigger_event", INVALID_EVENT_ID)
        dep = t.get("dependent_event", INVALID_EVENT_ID)
        valid_trig = isinstance(trig, int) and trig != INVALID_EVENT_ID and trig >= 0
        valid_dep = isinstance(dep, int) and dep != INVALID_EVENT_ID and dep >= 0
        if valid_trig:
            triggers[trig].append(i)
        if valid_dep:
            waiters[dep].append(i)
        nodes.append(
            {
                "id": i,
                "task_type": task_type,
                "type_name": type_name,
                "variant": int(t.get("variant_id", 0)),
                "request_id": int(t.get("request_id", -1)),
                "expert_offset": int(t.get("expert_offset", -1)),
                "kv_idx": int(t.get("kv_idx", -1)),
                "merge_task_offset": int(t.get("merge_task_offset", -1)),
                "task_offset": int(t.get("task_offset", -1)),
                "trigger_event": str(trig),
                "dependent_event": str(dep),
                "inputs": len(t.get("inputs") or []),
                "outputs": len(t.get("outputs") or []),
                "is_first": i in first_set,
            }
        )

    pair_events: dict[tuple[int, int], list[str]] = defaultdict(list)
    used_events = set(triggers) | set(waiters)
    for eid in used_events:
        srcs = triggers.get(eid, [])
        dsts = waiters.get(eid, [])
        if srcs and dsts:
            for s in srcs:
                for d in dsts:
                    pair_events[(s, d)].append(str(eid))
    edges = [
        {"source": s, "target": d, "events": sorted(es)}
        for (s, d), es in sorted(pair_events.items())
    ]

    levels = _compute_levels(len(nodes), edges)
    for n, lv in zip(nodes, levels):
        n["level"] = lv

    by_level: dict[int, list[dict]] = defaultdict(list)
    for n in nodes:
        by_level[n["level"]].append(n)
    max_rows = 0
    for lv, group in sorted(by_level.items()):
        group.sort(key=lambda x: x["id"])
        for row, n in enumerate(group):
            n["x"] = 24 + lv * 260
            n["y"] = 24 + row * 60
        max_rows = max(max_rows, len(group))
    width = max(900, 24 + (max(by_level) + 1) * 260 if by_level else 900)
    height = max(300, 24 + max_rows * 60 + 30)

    events = []
    for eid in sorted(used_events):
        idx = _event_index(eid)
        desc = all_events[idx] if 0 <= idx < len(all_events) else {}
        etype = int(desc.get("event_type", -1)) if isinstance(desc, dict) else -1
        events.append(
            {
                "id": str(eid),
                "index": idx,
                "nvshmem": bool(eid & NVSHMEM_EVENT_TAG),
                "event_type": etype,
                "event_name": _event_name(etype),
                "num_triggers": desc.get("num_triggers")
                if isinstance(desc, dict)
                else None,
                "trigger_tasks": len(triggers.get(eid, [])),
                "waiter_tasks": len(waiters.get(eid, [])),
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "events": events,
        "stats": {
            "tasks": len(nodes),
            "edges": len(edges),
            "events": len(events),
        },
        "width": width,
        "height": height,
    }


def render_html(view: dict, title: str = "MPK task graph") -> str:
    data = json.dumps(view, separators=(",", ":"), ensure_ascii=False).replace(
        "</", "<\\/"
    )
    return HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace(
        "__DATA__", data
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json_file", help="MPK task_graph_rank<N>.json")
    p.add_argument(
        "-o",
        "--output",
        default=None,
        help="output HTML path (default: alongside the input)",
    )
    p.add_argument("--title", default=None)
    args = p.parse_args(argv)
    src = Path(args.json_file)
    doc = json.loads(src.read_text())
    view = build_graph(doc)
    out = Path(args.output) if args.output else src.with_name(src.stem + "_viewer.html")
    out.write_text(render_html(view, args.title or src.name), encoding="utf-8")
    print(
        f"wrote {out}: {view['stats']['tasks']} tasks, {view['stats']['edges']} edges, {view['stats']['events']} events"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
