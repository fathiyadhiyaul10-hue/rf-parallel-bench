import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERIFIED_DIR = ROOT / "verified" / "topik_a"


def test_manifest_exists_and_valid():
    manifest_path = VERIFIED_DIR / "dataset_manifest.json"
    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert len(data) > 0


def test_iq_stream_shape_dtype_and_finite():
    stream_path = VERIFIED_DIR / "iq_stream_10M_complex64.npy"
    assert stream_path.exists(), f"Missing stream file: {stream_path}"

    iq = np.load(stream_path, mmap_mode="r")
    assert iq.ndim == 1
    assert iq.shape[0] == 10_000_000
    assert iq.dtype == np.complex64

    sample = np.asarray(iq[:100_000])
    assert np.isfinite(sample.real).all()
    assert np.isfinite(sample.imag).all()


def test_frames_npz_keys_and_finite():
    frames_path = VERIFIED_DIR / "frames_sintetis_N2x128.npz"
    assert frames_path.exists(), f"Missing frames archive: {frames_path}"

    with np.load(frames_path) as archive:
        assert len(archive.files) > 0
        first_key = archive.files[0]
        arr = archive[first_key]
        assert arr.size > 0
        if np.iscomplexobj(arr):
            assert np.isfinite(arr.real).all()
            assert np.isfinite(arr.imag).all()
        else:
            assert np.isfinite(arr).all()


def test_fft_reference_consistency():
    rng = np.random.default_rng(2026)
    frame = (rng.standard_normal(128) + 1j * rng.standard_normal(128)).astype(np.complex64)

    fft_ref = np.fft.fft(frame)
    ifft_back = np.fft.ifft(fft_ref)

    assert np.allclose(ifft_back, frame, rtol=1e-5, atol=1e-5)


def test_baseline_frame_psd_and_stream_chunk():
    from src.rf_baseline import compute_frame_psd, load_frames_npz, stream_iq_psd_chunks

    frames_path = VERIFIED_DIR / "frames_sintetis_N2x128.npz"
    _, frames, _ = load_frames_npz(frames_path)
    psd = compute_frame_psd(frames[:16], axis=-1)
    assert psd.shape == frames[:16].shape
    assert psd.dtype == np.float32
    assert np.isfinite(psd).all()

    stream_path = VERIFIED_DIR / "iq_stream_10M_complex64.npy"
    avg_psd = stream_iq_psd_chunks(stream_path, nfft=1024, chunk_samples=1_000_000)
    assert avg_psd.shape == (1024,)
    assert np.isfinite(avg_psd).all()
