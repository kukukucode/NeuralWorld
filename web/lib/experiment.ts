import practiceData from "../../music/tonality_practice.json";
import holdoutData from "../../music/tonality_holdout.json";
import { modes, renderPhrase, type Mode, type Phrase } from "./audio";
import type { Classifier, Corpus, Progress } from "./classifier";

export const practice: Corpus = practiceData;
export const holdout: Corpus = holdoutData;
export const keyNames = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
export const practiceCount = practice.keys.length * practice.phrases.length * modes.length;
export const holdoutCount = holdout.keys.length * holdout.phrases.length * modes.length;

export function assertDisjoint(training: Corpus, evaluation: Corpus) {
  const contour = (phrase: Phrase) => phrase.melody.map((note) => note - phrase.melody[0]).join(",");
  const names = new Set(training.phrases.map((phrase) => phrase.name));
  const contours = new Set(training.phrases.map(contour));
  if (evaluation.phrases.some((phrase) => names.has(phrase.name) || contours.has(contour(phrase)))) {
    throw new Error("練習用と評価用に同じ旋律が含まれています。");
  }
  if (evaluation.keys.some((key) => training.keys.includes(key))) {
    throw new Error("練習用と評価用に同じ主音が含まれています。");
  }
}

export type Row = { phrase: string; key: number; major: Mode; minor: Mode; melody: Mode };
export type Results = { rows: Row[]; correct: number; bothCorrect: number; melodyCorrect: number };

export function evaluate(classify: Classifier, evaluation: Corpus, progress?: Progress): Results {
  const rows: Row[] = [];
  let correct = 0;
  let bothCorrect = 0;
  const total = evaluation.phrases.length * evaluation.keys.length;
  for (const phrase of evaluation.phrases) {
    for (const key of evaluation.keys) {
      const major = classify(renderPhrase(phrase, key, "major"));
      const minor = classify(renderPhrase(phrase, key, "minor"));
      const melody = classify(renderPhrase(phrase, key, "major", false));
      correct += Number(major === "major") + Number(minor === "minor");
      bothCorrect += Number(major === "major" && minor === "minor");
      rows.push({ phrase: phrase.name, key, major, minor, melody });
      progress?.(rows.length, total);
    }
  }
  // Each melody-only waveform represents one clip of each label.
  return { rows, correct, bothCorrect, melodyCorrect: rows.length };
}

export type WorkerResponse =
  | { type: "progress"; phase: "practice" | "holdout"; done: number; total: number }
  | { type: "result"; results: Results }
  | { type: "error"; message: string };
