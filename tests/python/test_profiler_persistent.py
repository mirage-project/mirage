"""Test MPK trace labels with a CPU buffer and no CUDA build."""

import csv
import importlib.util
from pathlib import Path
from unittest.mock import Mock, patch

import torch


def test_sm100_profiler_task_names(tmp_path):
    path = (
        Path(__file__).resolve().parents[2] / "python/mirage/mpk/profiler_persistent.py"
    )
    spec = importlib.util.spec_from_file_location("profiler_persistent", path)
    profiler = importlib.util.module_from_spec(spec)
    writer = Mock()
    with patch.dict("sys.modules", {"tg4perfetto": writer}):
        spec.loader.exec_module(profiler)

    # One block and one group, followed by instantaneous events (type 2).
    tasks = {
        295: "TASK_MLA_PREFILL_TP8_SM100",
        296: "TASK_DFLASH_ATTENTION_SM100",
        297: "TASK_DFLASH_NORM_ROPE_SM100",
        298: "TASK_DFLASH_KV_STORE_SM100",
    }
    words = [(1 << 32) | 1]
    for i, task in enumerate(tasks):
        words.append(((100 + i) << 32) | (task << 2) | 2)
    buffer = torch.tensor(words, dtype=torch.int64)
    profiler.export_to_perfetto_trace(buffer, str(tmp_path / "trace.perfetto"))
    block = writer.TraceGenerator.return_value.create_group.return_value
    track = block.create_group.return_value.create_track.return_value
    assert [call.args[1] for call in track.instant.call_args_list] == [
        f"{name}_0" for name in tasks.values()
    ]

    csv_path = tmp_path / "trace.csv"
    profiler.export_to_csv(buffer, str(csv_path))
    with csv_path.open(newline="") as f:
        labels = {
            int(r["task_type_id"]): r["task_type_name"] for r in csv.DictReader(f)
        }
    assert labels == tasks
