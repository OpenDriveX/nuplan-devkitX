# Benchmarks

Full-scale closed-loop validation speed and numerical accuracy comparison between unmodified upstream [`motional/nuplan-devkit`](https://github.com/motional/nuplan-devkit) and `nuplan-devkitX` (`algo_exact` and `math_exact`).

## Setup

- Hardware: dual Intel Xeon Platinum 8352V (144 logical CPUs), 96 persistent city-grouped workers (`OMP_NUM_THREADS=1`, `PYTHONHASHSEED=1`)
- Dataset: full **nuPlan Val14** benchmark (1,118 scenarios across 4 cities per challenge), lazy map loading without pre-initializing all layers
- Protocol: median of 3 repetitions under identical scenario manifests and worker harnesses

## End-to-End Speed (1,118 Scenarios, 96 Workers)

### Val14 Non-Reactive (NR)

| Metric | Upstream | `algo_exact` (default) | `math_exact` |
|---|---:|---:|---:|
| Cold-to-done wall time | 536.70 s | 16.51 s [15.43..17.26] (**32.51×**) | 15.60 s [15.38..16.83] (**34.41×**) |
| Warm work wall time | 524.19 s | 10.18 s [9.37..10.50] (**51.50×**) | 10.02 s [9.46..10.94] (**52.30×**) |
| Total simulation + metric CPU | 36,864.8 s | 462.0 s (**79.80×**) | 499.5 s (**73.80×**) |
| Simulation / metric CPU | 33,114.7 / 3,750.1 s | 394.6 / 67.3 s (**55.69×** metric) | 442.1 / 57.4 s (**65.35×** metric) |
| Per-scenario median | 29.225 s | 0.289 s (**101.20×**) | 0.327 s (**89.25×**) |

### Val14 Reactive (R)

| Metric | Upstream | `algo_exact` (default) | `math_exact` |
|---|---:|---:|---:|
| Cold-to-done wall time | 878.28 s | 21.58 s [20.75..22.72] (**40.70×**) | 23.27 s [22.20..23.61] (**37.74×**) |
| Warm work wall time | 863.12 s | 14.55 s [14.26..15.48] (**59.31×**) | 15.89 s [15.86..16.55] (**54.31×**) |
| Total simulation + metric CPU | 58,812.9 s | 787.8 s (**74.66×**) | 848.8 s (**69.29×**) |
| Simulation / metric CPU | 55,286.3 / 3,526.6 s | 722.1 / 65.7 s (**53.71×** metric) | 793.9 / 54.9 s (**64.28×** metric) |
| Per-scenario median | 51.514 s | 0.578 s (**89.13×**) | 0.635 s (**81.08×**) |

## Accuracy and Parity

### Closed-Loop Score and Discrete Agreement

| Challenge | Scenarios | Upstream CLS | `algo_exact` CLS | CLS Diff (`algo - up`) | `math_exact` CLS | Discrete Agreement (`algo`) | Final Pose Err (`algo`, Med / P99 / Max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Val14 NR | 1,118 | 0.755959 | 0.755968 | `+8.40e-06` | 0.791893 | 1,118 / 1,118 (100.00%) | `4.62e-07` / `1.36e-04` / `6.91e+00 m` |
| Val14 R | 1,118 | 0.773256 | 0.773256 | `-8.10e-09` | 0.785339 | 1,118 / 1,118 (100.00%) | `5.80e-07` / `9.20e-05` / `2.43e-03 m` |

- Per-scenario score diff (`algo_exact` vs. upstream): Val14 NR mean `8.40e-06`, p99 `3.93e-08`, max `9.39e-03` (1 scenario above `1e-4`, zero discrete mismatch); Val14 R mean `1.21e-08`, p99 `1.85e-07`, max `6.21e-06` (0 scenarios above `1e-4`).
- Repeat determinism across 3 runs: `0.0` maximum score drift in both `algo_exact` and `math_exact`.

### `math_exact` Precision vs. 140-Digit `flint.arb` Oracles

| Operator | Upstream Error | `math_exact` Error |
|---|---:|---:|
| KinematicBicycle ODE (position / heading) | `2.79e-02 m` | `1.53e-16 m` / `8.74e-18 rad` |
| IDM ODE (position / velocity) | `3.00e-03 m` | `5.62e-16 m` / `1.29e-15 m/s` |
| UTM polyline projection | `7.11e-15 m` (Shapely) | `0.00e+00 m` |
| Swept OBB time-to-collision | `4.70e-02 s` (0.1 s grid) | `1.95e-17 s` |
| Savitzky-Golay UTM derivative | `4.76e-09` (SciPy) | `5.12e-10` |

Because `math_exact` removes upstream discretization errors (Euler integration, 0.1 s TTC grid quantization, finite-difference comfort boundaries), its aggregate CLS differs from upstream (`+0.0359` NR, `+0.0121` R) and should not be mixed with upstream scores in the same comparison table.

## Reproducing Locally

Run subsystem speed and accuracy checks with [bench_nuplan.py](bench_nuplan.py):

```bash
python benchmarks/bench_nuplan.py
```
