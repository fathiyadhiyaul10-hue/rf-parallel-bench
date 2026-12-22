from pathlib import Path
import numpy as np


def load_frames_npz(npz_path: Path):
    path = Path(npz_path)
    with np.load(path) as archive:
        keys = archive.files
        if not keys:
            raise ValueError(f"No arrays found in archive: {path}")
        first_key = keys[0]
        frames = np.asarray(archive[first_key])
        meta = {k: np.asarray(archive[k]) for k in keys if k != first_key}
    return first_key, frames, meta


def compute_frame_psd(frames: np.ndarray, axis: int = -1) -> np.ndarray:
    """Reference FFT-based power spectrum (linear) for Gate 1 parity checks."""
    arr = np.asarray(frames)
    spec = np.fft.fft(arr, axis=axis)
    return (np.abs(spec) ** 2).astype(np.float32)


def stream_iq_psd_chunks(
    stream_path: Path,
    nfft: int = 1024,
    chunk_samples: int = 1_000_000,
) -> np.ndarray:
    """Streaming chunked PSD accumulator for 10M complex64 IQ samples."""
    path = Path(stream_path)
    iq = np.load(path, mmap_mode="r")
    acc = np.zeros(nfft, dtype=np.float64)
    total_frames = 0

    for start in range(0, iq.shape[0], chunk_samples):
        seg = np.asarray(iq[start : start + chunk_samples])
        usable = (seg.shape[0] // nfft) * nfft
        if usable == 0:
            continue
        frames = seg[:usable].reshape(-1, nfft)
        spec = np.fft.fft(frames, axis=-1)
        acc += np.sum(np.abs(spec) ** 2, axis=0)
        total_frames += frames.shape[0]

    return acc / max(total_frames, 1)
