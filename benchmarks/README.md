# Benchmarks

Full-split closed-loop speed and numerical parity comparison between unmodified upstream [`motional/nuplan-devkit`](https://github.com/motional/nuplan-devkit) and `nuplan-devkitX` (`algo_exact` and `math_exact`).

## 1. Environment & Methodology

- **CPU hardware**: 48 pinned physical cores (balanced across NUMA 0/1) on dual Intel Xeon Platinum 8352V (72c/144t) with RAM-backed local storage for Val14 and local NVMe/ext4 for Test14 (`1,349` test `.db` files); host background load `< 1.1%` on selected cores.
- **GPU hardware**: single 100% exclusive NVIDIA GeForce RTX 4090 (24 GiB), continuously verified by a GPU process watchdog (`foreign_poll_hits == 0`, `CLEAN_PASS`).
- **Software & commits**: Python 3.13, PyTorch 2.16.0+cu132; `nuplan-devkitX` (`cfc0ce0`) vs. unmodified `motional/nuplan-devkit`.
- **Fair dual-baseline protocol**:
  - **Upstream Default**: unmodified upstream Hydra defaults (`worker=ray_distributed`, no thread overrides).
  - **Upstream Tuned**: unmodified upstream with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and matched worker count (`48` CPU workers / `12` GPU workers).
  - **`nuplan-devkitX` (`auto`)**: out-of-the-box hardware-adaptive defaults in `algo_exact` mode (zero manual overrides).
- **Timing scope**: **Outer Wall** measures full cold-to-done CLI process runtime (import, Hydra composition, scenario discovery, worker startup, simulation, metrics, and callbacks); **Inner Wall** measures in-process build + simulation + metric callbacks. All `nuplan-devkitX` CPU timings are medians of 3 repetitions.

## 2. Full 6-Split Closed-Loop Speed & Parity (3,302 Scenarios, Built-in `IDMPlanner`)

### Primary Out-of-the-Box & Tuned Comparison

| Split | Scenarios | Upstream Default Outer / Inner | Upstream Tuned Outer / Inner | `nuplan-devkitX` (`auto`) Outer / Inner | Speedup vs. Default (Outer / Inner) | Speedup vs. Tuned (Outer / Inner) | CLS (Up / X) | Per-Scenario MAE | Discrete Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Val14 NR** | 1,118 | 562.68 s / 544.97 s | 515.81 s / 507.08 s | **4.61 s** / **3.46 s** | **122.00×** / **157.32×** | **111.84×** / **146.39×** | 0.755959 / 0.755959 | `0.000000` | 1,118 / 1,118 (100%) |
| **Val14 R** | 1,118 | 821.85 s / 802.15 s | 759.17 s / 750.16 s | **11.23 s** / **10.16 s** | **73.16×** / **78.94×** | **67.58×** / **73.82×** | 0.773256 / 0.773256 | `0.000000` | 1,118 / 1,118 (100%) |
| **Test14-random NR** | 261 | 228.39 s / 207.17 s | 197.08 s / 188.52 s | **3.01 s** / **2.05 s** | **75.90×** / **101.11×** | **65.50×** / **92.01×** | 0.703915 / 0.703915 | `0.000000` | 261 / 261 (100%) |
| **Test14-random R** | 261 | 291.30 s / 270.73 s | 256.08 s / 246.98 s | **4.76 s** / **3.78 s** | **61.22×** / **71.68×** | **53.82×** / **65.39×** | 0.724219 / 0.724219 | `0.000000` | 261 / 261 (100%) |
| **Test14-hard NR** | 272 | 220.26 s / 202.66 s | 186.85 s / 177.93 s | **2.82 s** / **1.78 s** | **78.24×** / **113.85×** | **66.38×** / **99.96×** | 0.561589 / 0.561589 | `0.000000` | 272 / 272 (100%) |
| **Test14-hard R** | 272 | 275.20 s / 258.88 s | 240.79 s / 232.20 s | **4.42 s** / **3.33 s** | **62.25×** / **77.76×** | **54.46×** / **69.75×** | 0.622602 / 0.622602 | `0.000000` | 272 / 272 (100%) |
| **All 6 Splits Total** | **3,302** | **2,399.66 s** / **2,286.56 s** | **2,155.77 s** / **2,102.86 s** | **30.84 s** / **24.56 s** | **77.81×** / **93.10×** | **69.90×** / **85.62×** | Exact on all 6 splits | **`0.000000`** | **3,302 / 3,302 (100%)** |

### Stage Breakdown (Scenario Build vs. Simulation + Metrics)

| Split | Upstream Default (Build / Sim+Metrics) | Upstream Tuned (Build / Sim+Metrics) | `nuplan-devkitX` (Build / Sim+Metrics) | Build Speedup (vs. Tuned) | Sim+Metrics Speedup (vs. Tuned) |
|---|---:|---:|---:|---:|---:|
| **Val14 NR** (1,118) | 59.74 s / 470.91 s | 53.32 s / 444.73 s | **0.34 s** / **2.83 s** | **159.2×** | **157.0×** |
| **Val14 R** (1,118) | 60.17 s / 729.38 s | 55.09 s / 685.88 s | **0.44 s** / **8.93 s** | **125.8×** | **76.8×** |
| **Test14-random NR** (261) | 57.91 s / 137.32 s | 52.47 s / 126.87 s | **0.39 s** / **0.97 s** | **135.9×** | **130.9×** |
| **Test14-random R** (261) | 59.42 s / 198.68 s | 53.55 s / 184.10 s | **0.41 s** / **2.53 s** | **131.3×** | **72.7×** |
| **Test14-hard NR** (272) | 50.29 s / 139.48 s | 45.06 s / 123.52 s | **0.38 s** / **0.84 s** | **118.6×** | **146.5×** |
| **Test14-hard R** (272) | 50.20 s / 195.89 s | 44.96 s / 178.01 s | **0.35 s** / **2.42 s** | **127.7×** | **73.6×** |

## 3. External & Public Open-Source Neural Models (Exclusive RTX 4090, 12 Workers)

Both upstream and `nuplan-devkitX` execute identical, unmodified PyTorch model code and weights with authentic `DetectionsTracks` observations (`166,806` exact planner calls per 1,118-scenario Val14 split, zero compatibility shims).

| Workload (Full Val14, 1,118 Scenarios) | Upstream Tuned Inner / Outer (Build) | `nuplan-devkitX` Inner / Outer (Build) | E2E Speedup (Inner / Outer) | Build Speedup | CLS (Up / X) | Parity |
|---|---:|---:|---:|---:|---:|---|
| Custom PyTorch Neural Planner (`Val14 NR`) | 765.66 s / 771.88 s (10.24 s) | **37.21 s** / **39.61 s** (**0.20 s**) | **20.58×** / **19.49×** | **50.22×** | 0.296650 / 0.296650 | 1,118 / 1,118 **`0.000000`** MAE |
| Custom PyTorch Neural Planner (`Val14 R`) | 1,449.41 s / 1,456.19 s (11.27 s) | **51.93 s** / **54.37 s** (**0.22 s**) | **27.91×** / **26.78×** | **52.19×** | 0.333602 / 0.333602 | 1,118 / 1,118 **`0.000000`** MAE |
| [`ZhengYinan-AIR/Diffusion-Planner`](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (`Val14 NR`, official weights) | 4,437.91 s / 4,445.80 s (10.31 s) | **3,187.43 s** / **3,190.11 s** (**0.21 s**) | **1.39×** / **1.39×** | **49.10×** | 0.896559 / 0.897613 | Worker model forward accounts for >95% of time |

- **Amdahl's Law & pure non-model engine breakdown (`Diffusion-Planner`, sequential 8-scenario controlled run on exclusive RTX 4090)**:
  - Upstream Tuned: `366.70 s` inner = `294.22 s` model GPU + `72.49 s` non-model simulator/metrics.
  - `nuplan-devkitX` (`auto`): `204.03 s` inner = `197.76 s` model GPU + **`6.28 s`** non-model simulator/metrics (**`1.80×`** E2E, **`11.55×`** non-model engine, `8/8` strict **`0.000000`** MAE).

## 4. Dual-Mode (`math_exact`) & High-Precision Oracle Verification

| Split | `algo_exact` Outer Wall / CLS | `math_exact` Outer Wall / CLS |
|---|---:|---:|
| **Val14 NR** (1,118) | 4.61 s / 0.755959 | 6.20 s / 0.791894 |
| **Val14 R** (1,118) | 11.23 s / 0.773256 | 8.72 s / 0.785339 |
| **Test14-random NR** (261) | 3.01 s / 0.703915 | 3.32 s / 0.749770 |
| **Test14-random R** (261) | 4.76 s / 0.724219 | 3.85 s / 0.739723 |
| **Test14-hard NR** (272) | 2.82 s / 0.561589 | 3.67 s / 0.584615 |
| **Test14-hard R** (272) | 4.42 s / 0.622602 | 3.75 s / 0.639042 |

### `math_exact` Precision vs. 140-Digit `flint.arb` Oracles

| Operator | Upstream Error | `math_exact` Error |
|---|---:|---:|
| KinematicBicycle ODE (position / heading) | `2.79e-02 m` | `1.53e-16 m` / `8.74e-18 rad` |
| IDM ODE (position / velocity) | `3.00e-03 m` | `5.62e-16 m` / `1.29e-15 m/s` |
| UTM polyline projection | `7.11e-15 m` (Shapely) | `0.00e+00 m` |
| Swept OBB time-to-collision | `4.70e-02 s` (0.1 s grid) | `1.95e-17 s` |
| Savitzky-Golay UTM derivative | `4.76e-09` (SciPy) | `5.12e-10` |

Because `math_exact` removes upstream discretization approximations (Euler stepping, 0.1 s TTC grid quantization, finite-difference comfort boundaries), its aggregate CLS should be reported separately from upstream scores.

## 5. Reproducing Locally

```bash
# Subsystem speed and accuracy checks
python benchmarks/bench_nuplan.py

# Full Val14 NR / R closed-loop run with default hardware-adaptive auto config
python -m nuplan.planning.script.run_simulation \
  +simulation=closed_loop_nonreactive_agents \
  planner=idm_planner \
  scenario_builder=nuplan \
  scenario_filter=val14_split
```
