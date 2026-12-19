import assert from "node:assert/strict";
import test from "node:test";
import { renderPhrase } from "./audio";
import { assertDisjoint, evaluate, fit, holdout, practice } from "./experiment";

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
