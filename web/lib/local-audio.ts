import type { Mode } from "./audio";

type AudioFile = { id: number; name: string };
export type Evaluation = AudioFile & (
  | { status: "pending" }
  | { status: "ready"; predicted: Mode; actual: Mode | null }
  | { status: "error"; message: string }
);

// The worker accepts only waveform samples. Correct answers stay in the score table.
export type PredictionResponse = { mode: Mode } | { error: string };

export function scoreEvaluations(entries: readonly Evaluation[]) {
  let answered = 0;
  let correct = 0;
  for (const entry of entries) {
    if (entry.status !== "ready" || entry.actual === null) continue;
    answered++;
    if (entry.predicted === entry.actual) correct++;
  }
  return { answered, correct };
}
