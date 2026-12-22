# rf-parallel-bench

Parallel Systems Final Project - **Topic A: RF Signal Processing (CPU multi-core vs. GPU)**.

## Gate 0 Status
- Dataset verification: `A=LOLOS` (`verified/topik_a`)
- Artifacts verified:
  - `frames_sintetis_N2x128.npz` (15,000 frames, 5 modulations x 6 SNR, synthetic)
  - `iq_stream_10M_complex64.npy` (10,000,000 QPSK samples, SNR 10 dB, synthetic)
  - `dataset_manifest.json`
- Note: Synthetic datasets only; raw RadioML is not bundled. Large data artifacts (`.npy`, `.npz`, `.venv/`) are excluded via `.gitignore`.

## Repository Layout
- `src/` - Core RF signal processing implementations
- `bench/` - CPU multi-core vs. GPU benchmarks
- `tests/` - Verification and numerical accuracy tests
- `data/` - Local data notes/placeholders
- `results/` - Benchmark outputs and summaries
- `docs/` - Project notes and reports

## Setup & Verification
```powershell
py -m pip install -r requirements.txt
py download_verified_datasets.py verify --topik A
py -m pytest -v
