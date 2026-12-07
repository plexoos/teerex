# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.25.2", "pandas", "plotly"]
# ///
import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="GPU threads · event timings and memory")


@app.cell(hide_code=True)
async def _():
    import json
    import sys
    from pathlib import Path
    from statistics import geometric_mean

    import marimo as mo
    import pandas as pd
    from plotly.subplots import make_subplots

    from teerex.notebook_data import resolve_data_file

    if sys.platform == "emscripten":
        _root = Path("/tmp/teerex-memory")
        _base = str(mo.notebook_location())
        _directory = Path("public")
    else:
        _root = Path(__file__).resolve().parents[1]
        _base = None
        _directory = Path("data/multi_gpu_memory")
    _files = {}
    for _name in ("manifest.json", "runs.csv", "events.csv.gz", "memory.csv.gz", "pfrich-repeats.csv"):
        _files[_name] = await resolve_data_file(str(_directory / _name), root=_root, browser_base=_base)
    manifest = json.loads(_files["manifest.json"].read_text())
    runs = pd.read_csv(_files["runs.csv"])
    repeats = pd.read_csv(_files["pfrich-repeats.csv"])
    events = pd.read_csv(_files["events.csv.gz"])
    memory = pd.read_csv(_files["memory.csv.gz"])
    devices = {gpu["uuid"]: gpu["index"] for gpu in manifest["gpus"]}
    workloads = {
        "pfRICH · 10 × 20 GeV/c": "pfrich_n10",
        "pfRICH · 100 × 20 GeV/c": "pfrich_n100",
        "dRICH · 10 × 20 GeV/c": "drich_n10",
        "dRICH · 100 × 20 GeV/c": "drich_n100",
        "DUNE mock · 65,536 × 1 keV": "argon_balanced",
        "DUNE mock · 10 × 10 MeV": "argon_gpu_n10",
        "DUNE mock · 100 × 1 MeV": "argon_gpu_n100",
    }
    return devices, events, geometric_mean, make_subplots, manifest, memory, mo, pd, repeats, runs, workloads


@app.cell(hide_code=True)
def _(manifest, mo):
    mo.md(f"""
    # GPU threads · event timings and memory

    Four Geant4 workers prepare charged events. A native thread on each selected
    RTX 4090 takes an optical payload from the queue, runs transport, and collects hits.

    Simphony `{manifest["simphony_commit"][:9]}` repeated **{manifest["runs"]} runs**
    from `{manifest["archive_commit"][:9]}`, using the same seven electron sources,
    four seed pairs, and one- and two-GPU assignments. The timeline and memory curves
    below follow one process from startup through output writing and teardown.
    """)
    return


@app.cell(hide_code=True)
def _(mo, runs, workloads):
    workload = mo.ui.dropdown(options=workloads, value="DUNE mock · 65,536 × 1 keV", label="Workload")
    arm = mo.ui.radio(options={"One GPU": 1, "Two GPUs": 2}, value="Two GPUs", label="GPU configuration")
    replication = mo.ui.dropdown(options={f"{i}": i for i in sorted(runs.replication.unique())},
                                 value="0", label="Seed pair")
    window = mo.ui.radio(options=["Whole process", "All events", "First 10 event IDs", "Retained completions"],
                         value="Whole process", label="Time window")
    mo.hstack([workload, arm, replication, window], justify="start", wrap=True)
    return arm, replication, window, workload


@app.cell(hide_code=True)
def _(arm, events, memory, replication, runs, workload):
    selected = runs.loc[runs.condition.eq(workload.value) & runs.gpu_count.eq(arm.value)
                        & runs.replication.eq(replication.value)].iloc[0]
    run_events = events.loc[events.run_id.eq(selected.run_id)].sort_values("event_id")
    run_memory = memory.loc[memory.run_id.eq(selected.run_id)]
    return run_events, run_memory, selected


@app.cell(hide_code=True)
def _(devices, make_subplots):
    def trace_figure(run, frame, samples, view):
        if set(frame.run_id) != {run.run_id} or set(samples.run_id) != {run.run_id}:
            raise ValueError("Event and memory traces must belong to the selected process")
        origin = run.process_start_s
        cpu = frame.worker_id.map(lambda i: f"Geant4 {i}")
        gpu = frame.gpu_uuid.map(lambda uuid: f"GPU {devices[uuid]}")
        figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5],
                               vertical_spacing=0.08)
        for label, lanes, begin, end, color in [
            ("Geant4 preparation", cpu, "start_offset_s", "gpu_submit_time_offset_s", "#1f77b4"),
            ("Producer handoff", cpu, "gpu_wait_start_time_offset_s", "gpu_wait_end_time_offset_s", "#9aa6b2"),
            ("GPU host service", gpu, "gpu_service_start_offset_s", "gpu_service_end_offset_s", "#ed8b28"),
            ("GPU-thread cleanup", gpu, "gpu_service_end_offset_s", "gpu_release_time_offset_s", "#8d63a8"),
        ]:
            figure.add_bar(name=label, y=lanes.tolist(), x=(frame[end]-frame[begin]).tolist(),
                           base=(frame[begin]-origin).tolist(), orientation="h", width=0.6,
                           marker_color=color, row=1, col=1,
                           customdata=list(zip(frame.event_id, frame.num_photons, frame.gpu_uuid)),
                           hovertemplate=("Event %{customdata[0]} · %{y}<br>%{customdata[1]:,} photons"
                                          "<br>%{customdata[2]}<br>Duration %{x:.6f} s<extra>%{fullData.name}</extra>"))
        signals = [("Process RSS", "rss_mib", "#237a69")]
        colors = ["#b74932", "#405d9c"]
        for uuid in run.gpu_mask.split(","):
            idx = devices[uuid]
            signals.append((f"GPU {idx} memory", f"gpu{idx}_mib", colors[idx]))
        for name, col, color in signals:
            figure.add_scatter(name=name, x=(samples.offset_s-origin).tolist(), y=samples[col].tolist(),
                               mode="lines+markers", marker_size=2, line=dict(color=color, width=1.6),
                               connectgaps=False, row=2, col=1,
                               hovertemplate="%{x:.4f} s · %{y:,.1f} MiB<extra>%{fullData.name}</extra>")
        lanes = sorted(set(cpu)) + sorted(set(gpu))
        figure.update_yaxes(categoryorder="array", categoryarray=lanes[::-1], fixedrange=True, row=1, col=1)
        figure.update_yaxes(title_text="Process memory (MiB)", rangemode="tozero", row=2, col=1)
        start, stop = {
            "Whole process": (origin, run.process_end_s),
            "All events": (frame.start_offset_s.min(), frame.end_offset_s.max()),
            "First 10 event IDs": (frame.start_offset_s.min(), frame.nsmallest(10, "event_id").end_offset_s.max()),
            "Retained completions": (run.window_start_s, run.window_end_s),
        }[view]
        figure.add_vline(x=run.window_start_s-origin, line_dash="dot", line_color="#565656",
                         line_width=1, row="all", col=1)
        figure.update_xaxes(range=[start-origin, stop-origin])
        figure.update_xaxes(title_text="Seconds from process launch",
                            rangeslider=dict(visible=True, thickness=0.09, range=[0, run.process_end_s-origin]),
                            row=2, col=1)
        figure.update_layout(template="plotly_white", barmode="overlay", dragmode="pan", height=635,
                             legend=dict(orientation="h", y=1.12), margin=dict(t=62, b=42, l=74, r=22))
        return figure

    return (trace_figure,)


@app.cell(hide_code=True)
def _(devices, mo, pd, run_events, run_memory, selected, trace_figure, window):
    figure = trace_figure(selected, run_events, run_memory, window.value)
    _quantities = {"Host RSS": "rss_mib", **{
        f"GPU {devices[uuid]}": f"gpu{devices[uuid]}_mib" for uuid in selected.gpu_mask.split(",")
    }}
    _usage = pd.DataFrame([{
        "Memory (MiB)": name, "Nearest first event start": selected[f"{col}_first_event"],
        "Nearest last completion": selected[f"{col}_last_event"], "Highest sample": selected[f"{col}_peak"],
    } for name, col in _quantities.items()])
    mo.vstack([
        mo.md(f"""
        **Run `{selected.run_id}`** · Geant4/GPU seeds {selected.clhep_seed} / {selected.gpu_seed} ·
        {int(selected.raw_events)} events · {selected.samples:,} memory samples ·
        median sample interval {selected.median_sample_gap_ms:.2f} ms.
        {("Another compute client was observed on a selected GPU." if selected.other_compute_clients else "")}
        """),
        mo.ui.plotly(figure),
        mo.md("""
        Both panels share the Linux monotonic clock. The dotted line marks the eighth completion.
        Handoff includes queue backpressure. GPU host service includes staging, transport and
        synchronization. Drag the range slider to inspect an interval in both panels.

        Host RSS is the process's resident memory from Linux `/proc`. Each GPU curve shows
        driver-reported memory attributed to the simulation's compute PID on that physical device.
        GPU 1 is the single-device control. Samples target 5 ms spacing and can miss short peaks.
        """),
        mo.ui.table(_usage.round(1), selection=None, show_column_summaries=False),
    ])
    return (figure,)


@app.cell(hide_code=True)
def _(geometric_mean, manifest, mo, pd, runs, workloads):
    _table = []
    _peaks = []
    for _label, _case in workloads.items():
        _group = runs.loc[runs.condition.eq(_case)]
        _fresh = _group.pivot(index="replication", columns="gpu_count", values="events_per_s")
        _old = _group.pivot(index="replication", columns="gpu_count", values="archived_events_per_s")
        _ratios = _fresh[2] / _fresh[1]
        _dual = _group.loc[_group.gpu_count.eq(2)]
        _table.append({"Workload": _label, "Seed pairs": len(_ratios),
                       "1 GPU (events/s)": geometric_mean(_fresh[1]), "2 GPUs (events/s)": geometric_mean(_fresh[2]),
                       "Archived 2/1": geometric_mean(_old[2]/_old[1]), "Current 2/1": geometric_mean(_ratios),
                       "Min 2/1": _ratios.min(), "Max 2/1": _ratios.max(),
                       "Both GPUs in service (%)": 100*_dual.dual_service_overlap_fraction.mean()})
        for _n, _arm in _group.groupby("gpu_count"):
            _peaks.append({"Workload":_label, "GPUs":_n, "Runs":len(_arm),
                           "Host RSS (MiB)":_arm.rss_mib_peak.max(),
                           "GPU 0 (MiB)":_arm.gpu0_mib_peak.max(), "GPU 1 (MiB)":_arm.gpu1_mib_peak.max()})
    comparison = pd.DataFrame(_table)
    peaks = pd.DataFrame(_peaks)
    mo.vstack([
        mo.md(f"""
        ## Throughput and memory across seeds

        Each run contributes 64 completions after eight warm-up completions. Rates and matched
        two-to-one GPU ratios are geometric means across four seed pairs. The overlap column
        measures simultaneous host service during the retained window.
        Other compute clients appeared in {manifest["other_compute_client_runs"]} of {len(runs)} sampled runs.
        """),
        mo.ui.table(comparison.round(2), selection=None, page_size=7, show_column_summaries=False),
        mo.md("Highest observed memory over the four complete process lifetimes for each configuration. "
              "Each column has its own maximum. Blank GPU 0 entries identify one-GPU runs."),
        mo.ui.table(peaks.round(1), selection=None, page_size=14, show_column_summaries=False),
    ])
    return comparison, peaks


@app.cell(hide_code=True)
def _(geometric_mean, mo, pd, repeats, workloads):
    _labels = {case: label for label, case in workloads.items()}
    _rows = []
    for (_condition, _mode), _group in repeats.groupby(["condition", "mode"]):
        _rates = _group.pivot(index="replication", columns="gpu_count", values="events_per_s")
        _ratios = _rates[2] / _rates[1]
        _rows.append({"Workload": _labels[_condition], "Memory sampling": _mode,
                      "Seed pairs": len(_ratios), "Repeat 2/1": geometric_mean(_ratios),
                      "Seed pair 2": _ratios.loc[2]})
    mo.vstack([
        mo.md("""
        ### pfRICH diagnostic repeats

        In the primary 100-electron run for seed pair 2, the two-GPU arm had a 576 ms
        producer handoff and a 307 ms cleanup interval. It is included in the primary summary.
        The 32 diagnostic processes repeated both pfRICH workloads with sampling on and off,
        using identical seeds and producing identical hit files. The 0.12× result for
        that pair did not recur in either repeat.
        """),
        mo.ui.table(pd.DataFrame(_rows).round(2), selection=None, show_column_summaries=False),
    ])
    return


if __name__ == "__main__":
    app.run()
