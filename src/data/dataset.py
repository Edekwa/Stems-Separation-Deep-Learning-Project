import random
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

STEMS: Tuple[str, ...] = ("vocals", "drums", "bass", "other")


class MusdbShortDataset(Dataset):
    """MUSDB18-HQ dataset loading short fixed-length waveform segments.

    Tracks can be stored either as ``stem.wav`` files or as an MUSDB track
    directory containing ``mixture.wav`` and the four source stems.
    """

    def __init__(
        self,
        root: str | Path,
        segment_seconds: float = 3.0,
        sample_rate: int = 44_100,
        stems: Sequence[str] = STEMS,
        augment: bool = True,
        max_tracks: Optional[int] = None,
        seed: int = 42,
        fixed_segment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.segment_seconds = segment_seconds
        self.sample_rate = sample_rate
        self.stems = tuple(stems)
        self.augment = augment
        self.fixed_segment = fixed_segment
        self.rng = random.Random(seed)

        self.tracks = sorted(path for path in self.root.iterdir() if path.is_dir()) if self.root.is_dir() else []
        if max_tracks is not None:
            self.tracks = self.tracks[:max_tracks]
        if not self.tracks:
            raise FileNotFoundError(
                f"No MUSDB track folders found in {self.root}. "
                "Each track folder must contain mixture.wav and stem wav files."
            )

        self.track_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.tracks)

    def _load_track(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        if index in self.track_cache:
            return self.track_cache[index]

        track_dir = self.tracks[index]
        mixture_path = track_dir / "mixture.wav"
        if not mixture_path.is_file():
            raise FileNotFoundError(f"Missing {mixture_path}")

        mixture, sr = sf.read(mixture_path, dtype="float32", always_2d=True)
        if sr != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz, got {sr} Hz for {mixture_path}")

        sources = []
        for stem in self.stems:
            stem_path = track_dir / f"{stem}.wav"
            if not stem_path.is_file():
                raise FileNotFoundError(f"Missing {stem_path}")
            source, source_sr = sf.read(stem_path, dtype="float32", always_2d=True)
            if source_sr != self.sample_rate:
                raise ValueError(f"Expected {self.sample_rate} Hz, got {source_sr} Hz")
            if source.shape[0] != mixture.shape[0]:
                raise ValueError(f"Inconsistent length between mixture and {stem_path}")
            sources.append(source)

        result = (mixture, np.stack(sources, axis=0))
        self.track_cache[index] = result
        return result

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        mixture, sources = self._load_track(index)
        segment_length = int(self.segment_seconds * self.sample_rate)
        available = mixture.shape[0] - segment_length

        if available > 0:
            start = available // 2 if self.fixed_segment else self.rng.randint(0, available)
        else:
            start = 0
            segment_length = mixture.shape[0]

        mixture_segment = mixture[start : start + segment_length]
        source_segment = sources[:, start : start + segment_length, :]

        # Random gain and channel permutation are training-time MSS augmentations.
        if self.augment:
            mixture_segment = mixture_segment.copy()
            source_segment = source_segment.copy()

            gain = np.random.uniform(0.75, 1.25)
            mixture_segment *= gain
            source_segment *= gain

            if np.random.rand() < 0.5:
                # Positive-stride fancy indexing avoids negative NumPy strides.
                mixture_segment = mixture_segment[:, [1, 0]].copy()
                source_segment = source_segment[:, :, [1, 0]].copy()

        mixture_segment = np.ascontiguousarray(mixture_segment, dtype=np.float32)
        source_segment = np.ascontiguousarray(source_segment, dtype=np.float32)

        return {
            "mixture": torch.from_numpy(np.ascontiguousarray(mixture_segment.T)),
            "sources": torch.from_numpy(
                np.ascontiguousarray(source_segment.transpose(0, 2, 1))
            ),
            "track": str(self.tracks[index].name),
        }