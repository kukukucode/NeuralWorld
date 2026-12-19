export type Mode = "major" | "minor";
export const modes = ["major", "minor"] as const;
export const sampleRate = 16_000;

export type Phrase = {
  name: string;
  bpm: number;
  harmony: readonly string[];
  melody: readonly number[];
};

function addNote(track: Float32Array, pitch: number, start: number, end: number, gain: number) {
  const frequency = 440 * 2 ** ((pitch - 69) / 12);
  for (let i = start; i < end; i++) {
    const phase = (2 * Math.PI * frequency * (i - start)) / sampleRate;
    const envelope = Math.min(1, (i - start) / (0.015 * sampleRate), (end - 1 - i) / (0.045 * sampleRate));
    track[i] += gain * envelope * (Math.sin(phase) + 0.1 * Math.sin(2 * phase));
  }
}

export function renderPhrase(phrase: Phrase, key: number, mode: Mode, withHarmony = true) {
  const slot = (sampleRate * 30) / phrase.bpm;
  const track = new Float32Array(Math.round(phrase.melody.length * slot));
  phrase.melody.forEach((note, index) => {
    addNote(track, 60 + key + note, Math.round(index * slot), Math.round((index + 0.93) * slot), 0.17);
  });
  if (withHarmony) {
    const third = mode === "major" ? 4 : 3;
    const chords: Record<string, number[]> = { I: [0, third, 7], IV: [5, 5 + third, 12], V: [7, 11, 14] };
    const progression = [...phrase.harmony.map((name) => chords[name]), [0, 7]];
    progression.forEach(([bass, ...upper], bar) => {
      const start = Math.round(bar * 4 * slot);
      const end = Math.round((bar + 1) * 4 * slot);
      addNote(track, 36 + key + bass, start, end, 0.22);
      for (const interval of upper) addNote(track, 48 + key + interval, start, end, 0.15);
    });
  }
  return track;
}

const frameSize = 2048;
const hopSize = 1024;
const fftSize = 8192;
const window = Float64Array.from({ length: frameSize }, (_, i) => 0.5 * (1 - Math.cos((2 * Math.PI * i) / (frameSize - 1))));
const cosine = Float64Array.from({ length: fftSize / 2 }, (_, i) => Math.cos((-2 * Math.PI * i) / fftSize));
const sine = Float64Array.from({ length: fftSize / 2 }, (_, i) => Math.sin((-2 * Math.PI * i) / fftSize));
const reversedIndex = Uint16Array.from({ length: frameSize }, (_, index) => {
  let reversed = 0;
  for (let bit = fftSize; bit > 1; bit >>= 1) {
    reversed = (reversed << 1) | (index & 1);
    index >>= 1;
  }
  return reversed;
});

function fft(real: Float64Array, imaginary: Float64Array) {
  // The input is already in bit-reversed order.
  for (let width = 2; width <= fftSize; width *= 2) {
    const half = width / 2;
    const stride = fftSize / width;
    for (let start = 0; start < fftSize; start += width) {
      for (let k = 0; k < half; k++) {
        const left = start + k;
        const right = left + half;
        const cos = cosine[k * stride];
        const sin = sine[k * stride];
        const re = real[right] * cos - imaginary[right] * sin;
        const im = real[right] * sin + imaginary[right] * cos;
        real[right] = real[left] - re;
        imaginary[right] = imaginary[left] - im;
        real[left] += re;
        imaginary[left] += im;
      }
    }
  }
}

export function unitVector(values: Float64Array) {
  const length = Math.hypot(...values);
  if (!length) throw new Error("音の高さを検出できませんでした。");
  return values.map((value) => value / length);
}

/** Extract the same audio-only chroma and ending bass estimate as the Python experiment. */
export function pitchProfile(track: Float32Array) {
  const real = new Float64Array(fftSize);
  const imaginary = new Float64Array(fftSize);
  const spectrum = new Float64Array(fftSize / 2 + 1);
  const chroma = new Float64Array(12);
  const bass = new Float64Array(12);
  const frames = Math.floor((track.length - frameSize) / hopSize) + 1;
  for (let frame = 0; frame < frames; frame++) {
    real.fill(0);
    imaginary.fill(0);
    for (let i = 0; i < frameSize; i++) real[reversedIndex[i]] = track[frame * hopSize + i] * window[i];
    fft(real, imaginary);
    let peak = 0;
    for (let i = 0; i < spectrum.length; i++) {
      const power = Math.sqrt(real[i] ** 2 + imaginary[i] ** 2);
      spectrum[i] = power;
      peak = Math.max(peak, power);
    }
    for (let bin = 1; bin < spectrum.length - 1; bin++) {
      const left = spectrum[bin - 1];
      const mid = spectrum[bin];
      const right = spectrum[bin + 1];
      if (mid <= peak * 0.06 || mid <= left || mid <= right) continue;
      const offset = (0.5 * (left - right)) / (left - 2 * mid + right);
      const note = Math.round(69 + 12 * Math.log2(((bin + offset) * sampleRate) / (fftSize * 440)));
      if (note < 36 || note > 96) continue;
      chroma[note % 12] += mid;
      if (frame >= frames - 3 && note < 48) bass[note % 12] += mid;
    }
  }
  const reference = bass.some((value) => value > 0) ? bass : chroma;
  const center = reference.indexOf(Math.max(...reference));
  return unitVector(chroma.map((_, i) => chroma[(i + center) % 12]));
}
