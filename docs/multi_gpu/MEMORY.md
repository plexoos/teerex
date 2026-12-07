# GPU-thread replay with host and GPU memory

Simphony `82014d2c0` reproduced every event's genstep, photon, GPU-hit and Geant4-hit counts from `b0796fd44`. The two merged hit files from each of the 56 new processes were byte-identical to their archived counterparts. The liquid-argon workloads again gained about a factor of two in throughput with the second GPU. The RICH results varied more between launches. [Original study](README.md) · [Replay manifest and checksums](../../data/multi_gpu_memory/manifest.json)

Open the notebook and select a workload, GPU count, and seed pair. “Whole process” shows initialization and teardown. “All events” and “First 10 event IDs” zoom both the Geant4/GPU lanes and memory samples. All 56 runs are bundled and can be explored on a CPU-only machine. [Notebook](../../notebooks/timelines_multi_gpu_memory.py)

```bash
uv run marimo edit notebooks/timelines_multi_gpu_memory.py
```

## Throughput

The replay used the same two physical RTX 4090s, 40 available logical CPUs, four Geant4 workers, geometry files, physics configuration, particle settings, macros, and four Geant4/GPU seed pairs as the archive. Seed pairs were 50111/2100011, 60223/2200033, 70339/2300051 and 80447/2400077. Both arms explicitly selected `--gpu-dispatch threads`. Each run produced 72 events. Removing the first eight **completions** left 64 per run, or 3,584 across the study. The paired ratio divides two-GPU throughput by one-GPU throughput for the same seeds. Rates and ratios below are geometric means across four pairs. [Per-run measurements](../../data/multi_gpu_memory/runs.csv)

| Electron workload | Current events/s, 1 GPU → 2 | Archived 2/1 | Current 2/1 | Current seed range |
|---|---:|---:|---:|---:|
| pfRICH, 10 × 20 GeV/c | 2,358.80 → 3,831.37 | 1.86× | 1.62× | 0.82–2.46× |
| pfRICH, 100 × 20 GeV/c | 544.17 → 317.92 | 0.99× | 0.58× | 0.12–1.01× |
| dRICH, 10 × 20 GeV/c | 208.15 → 213.95 | 1.00× | 1.03× | 0.83–1.18× |
| dRICH, 100 × 20 GeV/c | 23.59 → 22.38 | 1.10× | 0.95× | 0.89–0.99× |
| DUNE mock, 10 × 10 MeV | 3.41 → 7.03 | 1.97× | 2.06× | 2.01–2.13× |
| DUNE mock, 100 × 1 MeV | 3.35 → 7.10 | 1.93× | 2.12× | 2.00–2.45× |
| DUNE mock, 65,536 × 1 keV | 3.90 → 7.57 | 1.96× | 1.94× | 1.82–2.03× |

On the three DUNE mock workloads the two GPU lanes were simultaneously in host-observed service for 94.7–95.8% of the retained window, compared with 85.9–90.3% in the archive. These intervals include staging and synchronization. On this shared host the sampler saw other compute clients during 42 of 56 process lifetimes. Contention, host scheduling and timing overhead limit comparisons of absolute rates between revisions.

### pfRICH timing repeats

One pfRICH 100-electron two-GPU launch (seed pair 2) had a maximum producer handoff of 576 ms and GPU-thread cleanup of 307 ms, while retained GPU service stayed below 0.87 ms per event. It remained in the primary mean. In 32 additional launches, each pfRICH workload, seed pair and GPU count ran once with the sampler and once without it. The same outlying pair gave 1.01× both times. Across all four seeds the 100-electron ratio was 1.03× with sampling and 1.04× without, close to the archived 0.99×. For 10 electrons those corresponding ratios were 1.88× and 1.95×. All diagnostic hit arrays matched their primary-run outputs. These repeats show launch-to-launch variability. They do not establish its cause. [Diagnostic timings](../../data/multi_gpu_memory/pfrich-repeats.csv)

## Memory over a run

For the balanced DUNE mock, two GPUs, seed pair 0, the first event started 1.00 s after launch. The nearest sample showed 538 MiB host RSS and 718 MiB on each GPU. At the last completion (10.58 s), RSS was 1,399 MiB and each GPU used 832 MiB. RSS reached 1,670 MiB at 10.69 s, after the last event. Each GPU peaked at 838 MiB during the process lifetime. The collector observed process exit at 11.11 s. [Time series](../../data/multi_gpu_memory/memory.csv.gz)

| Electron workload | Peak host RSS, 1 GPU (MiB) | Peak host RSS, 2 GPUs (MiB) | Peak GPU 0 / GPU 1, two-GPU arm (MiB) |
|---|---:|---:|---:|
| pfRICH, 10 | 467 | 617 | 1,646 / 1,468 |
| pfRICH, 100 | 472 | 625 | 1,646 / 1,646 |
| dRICH, 10 | 1,304 | 1,680 | 1,888 / 1,888 |
| dRICH, 100 | 1,469 | 1,847 | 1,890 / 1,890 |
| DUNE mock, 10 × 10 MeV | 1,277 | 1,431 | 838 / 840 |
| DUNE mock, 100 × 1 MeV | 1,202 | 1,365 | 838 / 838 |
| DUNE mock, 65,536 × 1 keV | 1,504 | 1,691 | 838 / 838 |

Each column reports its highest sample across four seeds. Maxima can occur at different times or in different runs. GPU numbers refer to the physical devices. GPU 1 served as the single-GPU control. [Per-run peaks](../../data/multi_gpu_memory/runs.csv)

## Sampling and verification

The external collector read Linux `/proc/<pid>/status` (`VmRSS`) and NVML's per-compute-process `usedGpuMemory` for each selected GPU. The 99,819 samples span process launch to exit with a target interval of 5 ms. The median interval was about 5.08 ms and the longest gap was 77.27 ms. A sampled peak is a lower bound. Some short RICH timelines have only six samples during event processing. Each sample uses the midpoint of its reads on Linux `CLOCK_MONOTONIC`. Subtracting the manifest's `run_origin_steady_ns` puts it on the event clock. The plotted seconds then use the observed launch time as zero.

NVML reports host PIDs and the simulator runs in a PID namespace. The collector identified the new compute client common to the selected UUIDs that disappeared when the simulation finished. Where several clients appeared during a job, it also required the candidate to be present at every sample from first service through last cleanup on each device. Other PIDs' allocations are excluded. GPU zeroes indicate that the selected PID had no active allocation reported on that device.

The original notebook bundle rebuilt byte-for-byte from `charged-native-multi-gpu-v1`. Recomputing the archived run, condition and paired summaries from the raw events also reproduced those three CSVs byte-for-byte. The replay used the same completion-window analysis. Simphony's checker validated all fresh timelines, and the paired analysis checked worker lanes, GPU UUIDs, event counts, and per-event hit digests for every one-/two-GPU pair. The local study directory `/workspaces/teerex-study/gpu-threads-82014d2` holds the frozen runtime, build configuration, raw measurements, replay scripts and diagnostics. [Bundled evidence](../../data/multi_gpu_memory/)
