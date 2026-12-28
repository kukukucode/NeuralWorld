import practice from "../../music/tonality_practice.json";
import { fit } from "./classifier";
import type { PredictionResponse } from "./local-audio";

// Train once on the bundled practice split, before accepting any evaluation audio.
const classify = fit(practice);

self.onmessage = ({ data }: MessageEvent<Float32Array>) => {
  let response: PredictionResponse;
  try {
    response = { mode: classify(data) };
  } catch (error) {
    response = { error: error instanceof Error ? error.message : "音源を判定できませんでした。" };
  }
  self.postMessage(response);
};
