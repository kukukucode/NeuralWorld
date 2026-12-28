import { fit } from "./classifier";
import { assertDisjoint, evaluate, holdout, practice, type WorkerResponse } from "./experiment";

function send(response: WorkerResponse) {
  self.postMessage(response);
}

self.onmessage = () => {
  try {
    assertDisjoint(practice, holdout);
    const classifier = fit(practice, (done, total) => send({ type: "progress", phase: "practice", done, total }));
    const results = evaluate(classifier, holdout, (done, total) => send({ type: "progress", phase: "holdout", done, total }));
    send({ type: "result", results });
  } catch (error) {
    send({ type: "error", message: error instanceof Error ? error.message : "実験を実行できませんでした。" });
  }
};
