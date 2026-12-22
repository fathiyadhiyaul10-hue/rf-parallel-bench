import numpy as np
import pytest

from src.rf_baseline import compute_frame_psd


def normalized_relative_error(ref: np.ndarray, cand: np.ndarray, eps: float = 1e-12) -> float:
    ref_arr = np.asarray(ref, dtype=np.float64)
    cand_arr = np.asarray(cand, dtype=np.float64)
    denom = max(float(np.linalg.norm(ref_arr)), eps)
    return float(np.linalg.norm(ref_arr - cand_arr) / denom)


@pytest.mark.parametrize("n_size", [64, 128, 256, 512, 1024])
def test_psd_normalized_relative_error_per_size(n_size: int):
    rng = np.random.default_rng(100 + n_size)
    frames = (
        rng.standard_normal((32, n_size)) + 1j * rng.standard_normal((32, n_size))
    ).astype(np.complex64)

    ref_psd = compute_frame_psd(frames, axis=-1)
    # Ganti bagian ini dengan fungsi kandidat CPU multi-core / GPU saat PR tim masuk
    cand_psd = (np.abs(np.fft.fft(frames, axis=-1)) ** 2).astype(np.float32)

    rel_err = normalized_relative_error(ref_psd, cand_psd)
    assert rel_err < 1e-4, f"N={n_size}: rel_err={rel_err:.3e} >= 1e-4"
