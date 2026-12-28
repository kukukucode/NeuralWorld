import assert from "node:assert/strict";
import test from "node:test";
import { renderPhrase } from "./audio";
import { fit } from "./classifier";
import { assertDisjoint, evaluate, holdout, practice } from "./experiment";
import { scoreEvaluations, type Evaluation } from "./local-audio";

test("rejects leaked melodies, including transpositions and renamed songs", () => {
  assert.doesNotThrow(() => assertDisjoint(practice, holdout));
  const song = practice.phrases[0];
  assert.throws(
    () => assertDisjoint(practice, {
      keys: holdout.keys,
      phrases: [{ ...song, name: "renamed", bpm: 120, melody: song.melody.map((note) => note + 2) }],
    }),
    /同じ旋律/,
  );
  assert.throws(() => assertDisjoint(practice, { ...holdout, keys: practice.keys }), /同じ主音/);
});

test("uploaded audio accuracy counts only predictions with an entered answer", () => {
  const unscored: Evaluation[] = [
    { id: 1, name: "waiting.wav", status: "pending" },
    { id: 2, name: "unreadable.wav", status: "error", message: "Decode failed" },
    { id: 3, name: "unlabeled.wav", status: "ready", predicted: "minor", actual: null },
  ];
  assert.deepEqual(scoreEvaluations(unscored), { answered: 0, correct: 0 });
  const first = { id: 4, name: "first.wav", status: "ready", predicted: "minor", actual: "major" } as const;
  const second = { id: 5, name: "second.wav", status: "ready", predicted: "minor", actual: "minor" } as const;
  assert.deepEqual(scoreEvaluations([...unscored, first, second]), { answered: 2, correct: 1 });
  assert.deepEqual(scoreEvaluations([...unscored, { ...first, actual: null }, second]), { answered: 1, correct: 1 });
});

test("a fixed model recognizes held-out pairs without learning from evaluation playback", () => {
  const classify = fit(practice);
  const probe = renderPhrase(holdout.phrases[0], holdout.keys[0], "major");
  const beforeEvaluation = classify(probe);
  const constantGuess = evaluate(() => "minor", holdout);
  assert.equal(constantGuess.correct, 16);

  const results = evaluate(classify, holdout);
  assert.equal(results.correct, 32);
  assert.equal(results.bothCorrect, 16);
  assert.equal(results.melodyCorrect, 16);
  assert.equal(classify(probe), beforeEvaluation);
});
