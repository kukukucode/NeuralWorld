"""Learn the value of short sounds from experienced rewards."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class AudioRewardMemory:
    """Associate an acoustic pattern with the mean reward that followed it."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.experiences: dict[tuple[float, ...], tuple[float, int]] = {}

    def _pattern(self, pcm: np.ndarray) -> tuple[float, ...]:
        mono = pcm.mean(axis=1) if pcm.ndim == 2 else pcm.astype(np.float64)
        peaks = []
        for part in np.array_split(mono, 3):
            # Sample the log-frequency contour directly from the waveform.
            length = 8 * len(part)
            spectrum = np.abs(np.fft.rfft((part - part.mean()) * np.hanning(len(part)), n=length))
            peak = int(np.argmax(spectrum[1:])) + 1
            peaks.append(float(np.log2(peak * self.sample_rate / length)))
        return tuple(peaks)

    @property
    def training_moves(self) -> int:
        return sum(count for _, count in self.experiences.values())

    def learn(self, pcm: np.ndarray, reward: float) -> None:
        pattern = self._pattern(pcm)
        total, count = self.experiences.get(pattern, (0.0, 0))
        self.experiences[pattern] = (total + reward, count + 1)

    def preferred_indices(self, previews: Sequence[np.ndarray]) -> tuple[int, ...]:
        if not self.experiences:
            return tuple(range(len(previews)))
        known = np.asarray(tuple(self.experiences))
        rewards = np.asarray([total / count for total, count in self.experiences.values()])
        values = []
        for pcm in previews:
            distance = np.square(known - self._pattern(pcm)).sum(axis=1)
            values.append(rewards[distance.argmin()])
        best = max(values)
        return tuple(index for index, value in enumerate(values) if value == best)
