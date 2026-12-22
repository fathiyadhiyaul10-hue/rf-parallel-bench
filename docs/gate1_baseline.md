# Gate 1 Baseline Summary

- Date: 2026-12-22
- Baseline Commit: `760a070` (`feat(src): add reference RF baseline and parity tests`)
- Dataset Gate: `A=LOLOS` (`verified/topik_a`)
- Pytest Status: `5 passed` (`tests/test_accuracy.py`)
- Reference Module: `src/rf_baseline.py` (`load_frames_npz`, `compute_frame_psd`, `stream_iq_psd_chunks`)
- Numerical Tolerance Notes: Define `rtol`/`atol` per parallel kernel PR before merging to `main`.
