from pathlib import Path
import numpy as np


def generate_seeded_iq_frames(
    out_path: Path,
    num_frames: int = 128,
    frame_len: int = 128,
    seed: int = 20261222,
) -> Path:
    rng = np.random.default_rng(seed)
    real = rng.standard_normal((num_frames, frame_len)).astype(np.float32)
    imag = rng.standard_normal((num_frames, frame_len)).astype(np.float32)
    iq = (real + 1j * imag).astype(np.complex64)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, iq_frames=iq, seed=np.array([seed], dtype=np.int64))
    return out_path


if __name__ == "__main__":
    target = Path("data/seeded_iq_frames.npz")
    generate_seeded_iq_frames(target)
    print(f"Saved: {target}")
