# Benchmarks

Full-scale closed-loop validation and test-split speed and numerical accuracy comparison between unmodified upstream [`motional/nuplan-devkit`](https://github.com/motional/nuplan-devkit) and `nuplan-devkitX` (`algo_exact` and `math_exact`).

## Full-Split Speed & Parity: Hardware-Adaptive Auto Defaults vs. Upstream Default

Comparison between unmodified upstream `nuplan-devkit` under its 100% default Hydra configuration (`worker=ray_distributed`, `threads_per_node=null` seeing all 144 host logical CPUs, no thread/affinity overrides) and `nuplan-devkitX` (`algo_exact`) under its default hardware-adaptive `SingleMachineParallelExecutor` (48 physical cores pinned, auto-resolved `32` forked city-grouped workers, `OMP_NUM_THREADS=1`, zero manual overrides) on dual Intel Xeon Platinum 8352V (72c/144t) servers. Val14 ran on RAM-backed local storage; Test14-random and Test14-hard ran on local ext4 disk (`1,349` test `.db` files).

| Benchmark Split | Scenarios | Upstream Default Outer Wall | `nuplan-devkitX` Outer / Inner Wall | Speedup (Outer / Inner) | Upstream CLS | `nuplan-devkitX` CLS | Discrete Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Val14 NR** | 1,118 | 473.60 s | **13.02 s** / **11.73 s** | **36.37×** / **40.38×** | 0.755959 | 0.755968 | 1,118 / 1,118 (100.00%) |
| **Val14 R** | 1,118 | 735.77 s | **18.26 s** / **17.04 s** | **40.29×** / **43.18×** | 0.773256 | 0.773256 | 1,118 / 1,118 (100.00%) |
| **Test14-random NR** | 261 | 265.29 s | **13.39 s** / **12.02 s** | **19.81×** / **22.08×** | 0.703915 | 0.703915 | 261 / 261 (100.00%) |
| **Test14-random R** | 261 | 350.51 s | **16.04 s** / **13.88 s** | **21.85×** / **25.25×** | 0.724219 | 0.724219 | 261 / 261 (100.00%) |
| **Test14-hard NR** | 272 | 255.41 s | **12.30 s** / **10.94 s** | **20.76×** / **23.36×** | 0.561589 | 0.561600 | 272 / 272 (100.00%) |
| **Test14-hard R** | 272 | 333.66 s | **14.73 s** / **12.69 s** | **22.65×** / **26.29×** | 0.622602 | 0.622602 | 272 / 272 (100.00%) |

- Repeat determinism across 3 repetitions: `0.0` maximum per-scenario score drift on all 6 splits (`<= 1.11e-16` official aggregate rounding).
- Against the archived 96-worker upstream Val14 baseline (`591.20 s` NR / `953.95 s` R), the 32-worker auto configuration reaches **50.41×** (NR) and **55.99×** (R) on inner wall time.

## Dual-Mode Breakdown & 96-Worker Historical Comparison

### Setup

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

## Latest End-to-End Optimization Pass (1,118 Scenarios, 96 Workers)

Same-harness 3-repeat median `[min..max]` comparison against prior baseline commit `16bc6c33c3` on the same dual Intel Xeon Platinum 8352V (144 logical CPUs) host with 96 persistent city-grouped `fork` workers (`OMP_NUM_THREADS=1`, `PYTHONHASHSEED=1`). Cold-to-done wall time includes package import, Hydra composition, scenario discovery, worker startup, warm simulation + metrics, `MetricFileCallback`, and `MetricAggregatorCallback`.

### Val14 Non-Reactive (NR)

| Metric | Prior Baseline (`algo_exact`) | Current (`algo_exact`) | Prior Baseline (`math_exact`) | Current (`math_exact`) |
|---|---:|---:|---:|---:|
| Cold-to-done wall time | 23.06 s [21.88..23.73] | **13.01 s** [12.91..13.77] (**1.77×**) | 22.22 s [21.59..23.06] | **13.76 s** [13.04..14.88] (**1.61×**) |
| Warm work wall time | 9.50 s [9.38..10.20] | **5.28 s** [5.27..5.68] (**1.80×**) | 9.57 s [9.08..10.03] | **5.99 s** [5.70..6.13] (**1.60×**) |
| `MetricFileCallback` wall time | 6.78 s [6.72..6.83] | **1.47 s** [1.47..1.56] (**4.61×**) | 6.55 s [6.49..6.58] | **1.42 s** [1.30..1.63] (**4.62×**) |
| Total simulation + metric CPU | 520.4 s | **348.2 s** (**1.49×**) | 551.3 s | **389.5 s** (**1.42×**) |
| Simulation / metric CPU | 391.7 / 129.4 s | **250.9 / 96.5 s** (**1.56× / 1.34×**) | 428.1 / 123.2 s | **291.8 / 96.7 s** (**1.47× / 1.27×**) |
| Per-scenario p95 / max | 1.752 / 2.598 s | **0.544 / 0.790 s** (**3.22× / 3.29×**) | 1.727 / 2.339 s | **0.580 / 0.852 s** (**2.98× / 2.75×**) |

### Val14 Reactive (R)

| Metric | Prior Baseline (`algo_exact`) | Current (`algo_exact`) | Prior Baseline (`math_exact`) | Current (`math_exact`) |
|---|---:|---:|---:|---:|
| Cold-to-done wall time | 27.77 s [27.62..27.83] | **17.13 s** [16.95..17.85] (**1.62×**) | 28.46 s [27.06..28.97] | **18.17 s** [17.91..18.52] (**1.57×**) |
| Warm work wall time | 14.69 s [14.41..14.71] | **9.33 s** [9.30..9.54] (**1.57×**) | 15.86 s [15.13..15.94] | **10.27 s** [9.99..10.61] (**1.54×**) |
| `MetricFileCallback` wall time | 6.82 s [6.73..6.82] | **1.47 s** [1.30..1.48] (**4.64×**) | 6.56 s [6.54..6.57] | **1.40 s** [1.35..1.50] (**4.69×**) |
| Total simulation + metric CPU | 834.0 s | **563.1 s** (**1.48×**) | 875.5 s | **636.8 s** (**1.37×**) |
| Simulation / metric CPU | 707.1 / 126.1 s | **474.9 / 88.1 s** (**1.49× / 1.43×**) | 760.3 / 115.2 s | **548.8 / 88.0 s** (**1.39× / 1.31×**) |
| Per-scenario p95 / max | 2.087 / 2.940 s | **0.897 / 1.308 s** (**2.33× / 2.25×**) | 2.122 / 3.144 s | **0.992 / 1.521 s** (**2.14× / 2.07×**) |

### Parity Against Prior Baseline (All 1,118 Scenarios per Challenge)

- **Val14 NR `algo_exact`**: CLS `0.755968` (`diff = -1.11e-16`), final pose max err `0.00e+00 m`, max metric diff `3.33e-16`, discrete agreement `1,118 / 1,118 (100.00%)`, 3-repeat max drift `0.00e+00`.
- **Val14 NR `math_exact`**: CLS `0.791893` (`diff = 0.00e+00`), final pose max err `0.00e+00 m`, max metric diff `0.00e+00`, discrete agreement `1,118 / 1,118 (100.00%)`, 3-repeat max drift `0.00e+00`.
- **Val14 R `algo_exact`**: CLS `0.773256` (`diff = +2.63e-14`), final pose med / p99 / max err `0.00e+00` / `9.31e-10` / `2.33e-09 m`, max metric diff `3.23e-11`, discrete agreement `1,118 / 1,118 (100.00%)`, 3-repeat max pose/metric drift `0.00e+00` (`1.11e-16` agg sum rounding).
- **Val14 R `math_exact`**: CLS `0.785339` (`diff = -7.77e-16`), final pose med / p99 / max err `0.00e+00` / `0.00e+00` / `1.16e-10 m`, max metric diff `3.19e-12`, discrete agreement `1,118 / 1,118 (100.00%)`, 3-repeat max drift `0.00e+00`.

## Reproducing Locally

Run subsystem speed and accuracy checks with [bench_nuplan.py](bench_nuplan.py):

```bash
python benchmarks/bench_nuplan.py
```
