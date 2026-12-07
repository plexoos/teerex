"""Verify the measured memory bundle, clock alignment, and both GPU configurations."""
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean

import numpy as np
import pandas as pd
import pytest

from notebooks.timelines_multi_gpu_memory import app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def notebook():
    return app.run()[1]


def test_measurements_match_the_manifest_and_original_cases(notebook):
    bundle = ROOT / "data/multi_gpu_memory"
    manifest = json.loads((bundle / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((bundle / name).read_bytes()).hexdigest() == expected
    runs = notebook["runs"].set_index("run_id")
    archived = pd.read_csv(ROOT / "data/multi_gpu/run-summary.csv").set_index("run_id").loc[runs.index]
    for col in ("condition", "gpu_mask", "clhep_seed", "gpu_seed", "warmup_events", "threads"):
        assert runs[col].equals(archived[col])
    assert np.allclose(runs.archived_events_per_s, archived.events_per_s)
    events = notebook["events"]
    memory = notebook["memory"]
    assert len(events) == manifest["raw_events"] == 4032
    assert len(runs) == manifest["runs"] == 56
    assert len(memory) == manifest["memory_samples"] == runs.samples.sum()
    assert set(memory.run_id) == set(events.run_id) == set(runs.index)
    for run_id, samples in memory.groupby("run_id"):
        run = runs.loc[run_id]
        frame = events.loc[events.run_id.eq(run_id)]
        assert len(samples) == run.samples
        assert samples.offset_s.diff().dropna().gt(0).all()
        assert run.process_start_s <= samples.offset_s.iloc[0] < frame.start_offset_s.min()
        assert frame.end_offset_s.max() < samples.offset_s.iloc[-1] <= run.process_end_s
        assert sorted(frame.event_id) == list(range(72))
        assert ((frame.end_offset_s > run.window_start_s).sum()
                / (frame.end_offset_s.max() - run.window_start_s)) == pytest.approx(run.events_per_s)
        assert set(frame.gpu_uuid) == set(run.gpu_mask.split(","))
        for col in ("rss_mib", "gpu0_mib", "gpu1_mib"):
            if col == "gpu0_mib" and run.gpu_count == 1:
                assert samples[col].isna().all()
            else:
                assert samples[col].max() == pytest.approx(run[f"{col}_peak"])
                assert samples.loc[samples.offset_s.between(frame.start_offset_s.min(), frame.end_offset_s.max()),
                                   col].gt(0).any()


@pytest.mark.parametrize("ngpu", (1, 2))
def test_event_lanes_and_memory_share_one_clock(notebook, ngpu):
    run = notebook["runs"].query("condition == 'argon_balanced' and replication == 2 and gpu_count == @ngpu").iloc[0]
    events = notebook["events"].loc[lambda df: df.run_id.eq(run.run_id)].sort_values("event_id")
    samples = notebook["memory"].loc[lambda df: df.run_id.eq(run.run_id)]
    figure = notebook["trace_figure"](run, events, samples, "First 10 event IDs")
    cpu, _, service, _, rss, *gpu = figure.data
    assert len(gpu) == ngpu
    assert set(service.y) == {f"GPU {notebook['devices'][uuid]}" for uuid in events.gpu_uuid}
    np.testing.assert_allclose(cpu.base, events.start_offset_s - run.process_start_s)
    np.testing.assert_allclose(rss.x, samples.offset_s - run.process_start_s)
    np.testing.assert_allclose(rss.y, samples.rss_mib)
    for trace, uuid in zip(gpu, run.gpu_mask.split(","), strict=True):
        idx = notebook["devices"][uuid]
        assert trace.name == f"GPU {idx} memory"
        np.testing.assert_allclose(trace.y, samples[f"gpu{idx}_mib"])
    assert figure.layout.xaxis.matches == "x2"
    assert figure.layout.xaxis2.range[1] == pytest.approx(events.head(10).end_offset_s.max() - run.process_start_s)
    with pytest.raises(ValueError, match="selected process"):
        notebook["trace_figure"](run, events, notebook["memory"], "Whole process")


def test_summary_uses_all_matched_seeds(notebook):
    table = notebook["comparison"].set_index("Workload")
    for label, case in notebook["workloads"].items():
        group = notebook["runs"].loc[lambda df: df.condition.eq(case)]
        rates = group.pivot(index="replication", columns="gpu_count", values="events_per_s")
        assert len(rates) == table.loc[label, "Seed pairs"] == 4
        assert geometric_mean(rates[2] / rates[1]) == pytest.approx(table.loc[label, "Current 2/1"])
