import importlib.util
import json
import subprocess
import sys
from pathlib import Path

VIEWER_PATH = (
    Path(__file__).resolve().parents[2] / "python/mirage/mpk/task_graph_viewer.py"
)
INVALID = 0x7FFFFFFFFFFFFFFE


def _viewer():
    spec = importlib.util.spec_from_file_location("task_graph_viewer", VIEWER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sample():
    def task(task_type, trigger, dependent, request=-1):
        return {
            "task_type": task_type,
            "variant_id": 0,
            "inputs": [],
            "outputs": [],
            "trigger_event": trigger,
            "dependent_event": dependent,
            "request_id": request,
            "expert_offset": -1,
            "kv_idx": -1,
            "merge_task_offset": -1,
            "task_offset": -1,
        }

    return {
        "all_tasks": [
            task(101, 1, INVALID),
            task(102, 2, 1),
            task(120, 3, 2, request=0),
            task(120, 3, 2, request=1),
        ],
        "all_events": [
            {
                "event_type": 911,
                "num_triggers": 1,
                "first_task_id": 0,
                "last_task_id": 0,
            },
            {
                "event_type": 901,
                "num_triggers": 1,
                "first_task_id": 0,
                "last_task_id": 0,
            },
            {
                "event_type": 901,
                "num_triggers": 1,
                "first_task_id": 1,
                "last_task_id": 1,
            },
            {
                "event_type": 901,
                "num_triggers": 2,
                "first_task_id": 2,
                "last_task_id": 3,
            },
        ],
        "first_tasks": [0],
    }


def test_build_graph_links_tasks_through_events():
    viewer = _viewer()
    graph = viewer.build_graph(_sample())
    assert graph["stats"] == {"tasks": 4, "edges": 3, "events": 3}
    assert [(e["source"], e["target"]) for e in graph["edges"]] == [
        (0, 1),
        (1, 2),
        (1, 3),
    ]
    assert [n["level"] for n in graph["nodes"]] == [0, 1, 2, 2]
    assert graph["nodes"][0]["type_name"] == "TASK_EMBEDDING"
    assert graph["nodes"][0]["is_first"]
    assert graph["events"][0]["event_name"] == "EVENT_LAUNCH_TASKS"


def test_render_html_embeds_the_graph():
    viewer = _viewer()
    graph = viewer.build_graph(_sample())
    page = viewer.render_html(graph, "My graph")
    assert "MPK Task Graph" in page
    assert "graph-data" in page and "<svg" in page
    start = page.index('id="graph-data">') + len('id="graph-data">')
    end = page.index("</script>", start)
    embedded = json.loads(page[start:end])
    assert embedded["stats"]["tasks"] == 4
    assert embedded["edges"][1]["events"] == ["2"]


def test_cli_writes_html(tmp_path):
    source = tmp_path / "task_graph_rank0.json"
    output = tmp_path / "graph.html"
    source.write_text(json.dumps(_sample()))
    subprocess.run(
        [sys.executable, str(VIEWER_PATH), str(source), "-o", str(output)], check=True
    )
    assert output.exists()
    assert "graph-data" in output.read_text()
