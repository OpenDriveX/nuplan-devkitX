<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.png">
    <img alt="nuplan-devkitX" src="docs/assets/logo-light.png" width="380">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/nuplan-devkitX/"><img src="https://img.shields.io/pypi/v/nuplan-devkitX" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.12+-important" alt="Python version" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="Apache-2.0 License" /></a>
  <a href="https://arxiv.org/abs/2106.11810"><img src="https://img.shields.io/badge/arXiv-2106.11810-b31b1b.svg" alt="nuPlan Paper" /></a>
</p>

<p align="center">
  <img alt="nuplan-devkitX Val14 closed-loop speed comparison" src="docs/assets/benchmark.png" width="680"><br>
  <sub>Full Val14 (1,118 scenarios, IDM, 48-core CPU · 100% discrete parity, 0.000000 MAE) · <a href="benchmarks/README.md">Full methodology, tuned baselines, external models &amp; parity &rarr; benchmarks/README.md</a></sub>
</p>

## nuplan-devkitX: Fast, Dual-Mode Simulation Engine for nuPlan

`nuplan-devkitX` is a drop-in fork of [`motional/nuplan-devkit`](https://github.com/motional/nuplan-devkit) backed by a native C++ simulation and metric engine. Run existing `import nuplan` planners, Hydra configs, open- and closed-loop challenges, and `nuplan_cli` tools directly.

- **Fast**: [up to 122x faster end-to-end](benchmarks/README.md) closed-loop simulation and evaluation (`77.8x` across all 6 official splits)
- **Drop-in compatible**: preserves the `nuplan` API, Hydra configuration hierarchy, and `nuplan_cli` commands unchanged
- **Dual numerical modes**: reproduces upstream discrete outcomes (`100%` agreement, `0.000000` MAE) in `algo_exact`, or switches to continuous-time ODE and exact geometry solvers in `math_exact`

See [dataset setup](docs/dataset_setup.md), [metrics](docs/metrics_description.md), or the [tutorials](tutorials/).

## Execution modes

`nuplan-devkitX` supports two numerical modes with isolated per-mode caches:

- `algo_exact`: reproduces upstream algorithms, physics models, and discrete metric outcomes across every scenario.
- `math_exact`: replaces discrete approximations with continuous-time KinematicBicycle and IDM ODE solvers, exact UTM polyline projection, and swept OBB time-to-collision.

Switch modes via environment variable (`NUPLAN_MATH_MODE=math_exact`) or Python context manager:

```python
from nuplan._fast import get_math_mode, math_mode

with math_mode("math_exact"):
    assert get_math_mode() == "math_exact"
```

## Installation

```bash
# With uv
uv pip install nuplan-devkitX

# Or pip
pip install nuplan-devkitX

# With optional ML or distributed extras
pip install "nuplan-devkitX[torch,ray]"
```

See [docs/dataset_setup.md](docs/dataset_setup.md) to download the nuPlan dataset and set `NUPLAN_DATA_ROOT`, `NUPLAN_MAPS_ROOT`, and `NUPLAN_EXP_ROOT`.

## Usage

Import `nuplan` and run standard Hydra simulations as usual:

```bash
python -m nuplan.planning.script.run_simulation \
  +simulation=closed_loop_nonreactive_agents \
  planner=idm_planner \
  scenario_builder=nuplan_mini
```

### Runtime controls

| Environment variable | Value | Purpose |
|---|---|---|
| `NUPLAN_MATH_MODE` | `algo_exact` | `algo_exact` matches upstream algorithms; `math_exact` uses continuous-time ODE and exact geometry solvers. |
| `NUPLAN_FAST` | `1` | Set to `0` to fall back to vanilla upstream Python code paths. |
| `NUPLAN_FAST_CPP` | `1` | Set to `0` to disable the C++ extension and use the pure-Python fast path. |
| `NUPLAN_MAX_WORKERS` | `auto` | Set a positive integer to override automatic local worker sizing. |
| `OMP_NUM_THREADS` | `auto` | Override per-worker BLAS/OpenMP thread pinning. |
| `NUPLAN_SKIP_METRIC_SUMMARY` | `0` | Set to `1` to skip `MetricSummaryCallback` PDF generation. |

## Documentation

Guides and notebooks cover [dataset setup](docs/dataset_setup.md), [metrics](docs/metrics_description.md) and [aggregation](docs/nuplan_metrics_aggeregation.md), the [database schema](docs/nuplan_schema.md), [baselines](docs/baselines.md), [FAQ](docs/faq.md), [tutorials](tutorials/), and [full benchmarks](benchmarks/README.md). Run `nuplan_cli --help` to inspect database utilities.

## Acknowledgments

- [nuplan-devkit](https://github.com/motional/nuplan-devkit)

## License

Upstream [`motional/nuplan-devkit`](https://github.com/motional/nuplan-devkit) and this fork are licensed under the [Apache License, Version 2.0](LICENSE).

```bibtex
@inproceedings{nuplan,
  title     = {NuPlan: A closed-loop ML-based planning benchmark for autonomous vehicles},
  author    = {H. Caesar, J. Kabzan, K. Tan et al.},
  booktitle = {CVPR ADP3 workshop},
  year      = {2021},
}
```
