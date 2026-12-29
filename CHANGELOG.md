# Changelog

## [0.3.1](https://github.com/OpenDriveX/nuplan-devkitX/compare/v0.3.0...v0.3.1) (2026-12-29)


### Bug Fixes

* **tests:** guard Linux-only /proc and fork checks and align Windows wheel tests ([#14](https://github.com/OpenDriveX/nuplan-devkitX/issues/14)) ([896d619](https://github.com/OpenDriveX/nuplan-devkitX/commit/896d6194fc0590ed746980c7a0f1d8c5dca494d0))

## [0.3.0](https://github.com/OpenDriveX/nuplan-devkitX/compare/v0.2.1...v0.3.0) (2026-12-29)


### Features

* **eval,training:** add GIL-free C++20 native closed-loop engine, external-model fast path, Trackio, Safetensors, SequentialLR, and opt-in Accelerate backend ([a738178](https://github.com/OpenDriveX/nuplan-devkitX/commit/a7381786d1bfb15062d886eb269e36175e81bdd7))


### Bug Fixes

* **sim,maps,external:** resolve audited C++20/Python implicit invariants, BVH tie-breaks, timm RasterModel bugs, and preserve exact DetectionsTracks type identity ([a738178](https://github.com/OpenDriveX/nuplan-devkitX/commit/a7381786d1bfb15062d886eb269e36175e81bdd7))


### Performance Improvements

* **sim,external:** accelerate 6-split closed-loop simulation (77.8x E2E) and external GPU neural planners (20.6x–27.9x Val14) with 0.000000 MAE ([a738178](https://github.com/OpenDriveX/nuplan-devkitX/commit/a7381786d1bfb15062d886eb269e36175e81bdd7))


### Documentation

* **benchmarks:** refresh transparent speed card and full-split community benchmark report ([a738178](https://github.com/OpenDriveX/nuplan-devkitX/commit/a7381786d1bfb15062d886eb269e36175e81bdd7))


### Build System & Dependencies

* **deps:** upgrade docs/requirements.txt (docutils 0.23.2, sphinx 9.2.0) and refresh uv.lock ([a738178](https://github.com/OpenDriveX/nuplan-devkitX/commit/a7381786d1bfb15062d886eb269e36175e81bdd7))

## [0.2.1](https://github.com/OpenDriveX/nuplan-devkitX/compare/v0.2.0...v0.2.1) (2026-12-20)


### Features

* **typing:** add PEP 561 py.typed marker, cross-platform PR CI, and SHA-pinned Actions ([#7](https://github.com/OpenDriveX/nuplan-devkitX/issues/7)) ([3a23106](https://github.com/OpenDriveX/nuplan-devkitX/commit/3a231066e0a994cb4389670498f99db2fb0ac64f))
