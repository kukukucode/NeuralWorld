"""Learn major and minor pitch-class profiles from audio."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np

Mode = Literal["major", "minor"]
MODES: tuple[Mode, ...] = ("major", "minor")


def pitch_profile(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Extract chroma from spectral peaks and align it to an estimated tonal center."""
    frame_size, fft_size = 2048, 8192
    frames = np.lib.stride_tricks.sliding_window_view(waveform, frame_size)[::1024]
    spectra = np.abs(np.fft.rfft(frames * np.hanning(frame_size), n=fft_size))
    middle = spectra[:, 1:-1]
    frame, bin_index = np.nonzero(
        (middle > spectra[:, :-2])
        & (middle > spectra[:, 2:])
        & (middle > 0.06 * spectra.max(axis=1, keepdims=True))
    )
    bin_index += 1
    peaks = spectra[frame, bin_index]
    left = spectra[frame, bin_index - 1]
    right = spectra[frame, bin_index + 1]
    offset = 0.5 * (left - right) / (left - 2 * peaks + right)
    frequencies = (bin_index + offset) * sample_rate / fft_size
    notes = np.rint(69 + 12 * np.log2(frequencies / 440)).astype(int)
    audible = (notes >= 36) & (notes <= 96)
    chroma = np.bincount(notes[audible] % 12, weights=peaks[audible], minlength=12)
    if not chroma.any():
        raise ValueError("no pitched content detected")

    # The controlled pieces close on the tonic. Estimate it from the final bass,
    # using the same waveform the classifier receives.
    ending_bass = (frame >= len(frames) - 3) & (notes >= 36) & (notes < 48)
    bass_chroma = np.bincount(notes[ending_bass] % 12, weights=peaks[ending_bass], minlength=12)
    center = int(np.argmax(bass_chroma if bass_chroma.any() else chroma))
    return np.roll(chroma, -center) / np.linalg.norm(chroma)


class ModeClassifier:
    """Use cosine similarity to the profiles learned from labeled practice audio."""

    def __init__(self, examples: Iterable[tuple[np.ndarray, Mode]]) -> None:
        groups: dict[Mode, list[np.ndarray]] = {mode: [] for mode in MODES}
        for profile, mode in examples:
            groups[mode].append(profile)
        if any(not group for group in groups.values()):
            raise ValueError("training needs both major and minor examples")
        means = np.stack([np.mean(groups[mode], axis=0) for mode in MODES])
        self.profiles = means / np.linalg.norm(means, axis=1, keepdims=True)

    def predict(self, profile: np.ndarray) -> Mode:
        return MODES[int(np.argmax(self.profiles @ profile))]
