import { modes, pitchProfile, renderPhrase, unitVector, type Mode, type Phrase } from "./audio";

export type Corpus = { keys: readonly number[]; phrases: readonly Phrase[] };
export type Classifier = (waveform: Float32Array) => Mode;
export type Progress = (done: number, total: number) => void;

export function fit(training: Corpus, progress?: Progress): Classifier {
  const profiles: Record<Mode, Float64Array> = { major: new Float64Array(12), minor: new Float64Array(12) };
  let done = 0;
  const total = training.phrases.length * training.keys.length * modes.length;
  for (const phrase of training.phrases) {
    for (const key of training.keys) {
      for (const mode of modes) {
        const profile = pitchProfile(renderPhrase(phrase, key, mode));
        profile.forEach((value, i) => { profiles[mode][i] += value; });
      }
      done += modes.length;
      progress?.(done, total);
    }
  }
  const major = unitVector(profiles.major);
  const minor = unitVector(profiles.minor);
  return (waveform) => {
    const chroma = pitchProfile(waveform);
    const score = chroma.reduce((sum, value, i) => sum + value * (major[i] - minor[i]), 0);
    return score >= 0 ? "major" : "minor";
  };
}
