"use client";

import { useEffect, useRef, useState } from "react";
import { sampleRate, type Mode } from "../lib/audio";
import { scoreEvaluations, type Evaluation, type PredictionResponse } from "../lib/local-audio";

const modeLabel: Record<Mode, string> = { major: "長調", minor: "短調" };

async function decode(file: File): Promise<Float32Array<ArrayBuffer>> {
  try {
    const context = new OfflineAudioContext(1, 1, sampleRate);
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    const mono = new Float32Array(decoded.length);
    const channels = decoded.numberOfChannels;
    for (let channel = 0; channel < channels; channel++) {
      const samples = decoded.getChannelData(channel);
      for (let i = 0; i < mono.length; i++) mono[i] += samples[i] / channels;
    }
    return mono;
  } catch {
    throw new Error("この音源を読み込めませんでした。ブラウザが対応する音声ファイルを選んでください。");
  }
}

export default function LocalAudioEvaluation() {
  const [entries, setEntries] = useState<Evaluation[]>([]);
  const nextId = useRef(0);
  const worker = useRef<Worker | null>(null);
  const batch = useRef<AbortController | null>(null);
  const pending = entries.some((entry) => entry.status === "pending");
  const { answered, correct } = scoreEvaluations(entries);
  const accuracy = answered ? new Intl.NumberFormat("ja-JP", {
    style: "percent", maximumFractionDigits: 1,
  }).format(correct / answered) : "—";

  useEffect(() => () => {
    batch.current?.abort();
    batch.current = null;
    worker.current?.terminate();
    worker.current = null;
  }, []);

  function requestPrediction(waveform: Float32Array<ArrayBuffer>, signal: AbortSignal) {
    const task = worker.current ??= new Worker(new URL("../lib/local-audio.worker.ts", import.meta.url), { type: "module" });
    return new Promise<Mode>((resolve, reject) => {
      function cleanup() {
        signal.removeEventListener("abort", abort);
        task.onmessage = null;
        task.onerror = null;
      }
      function abort() {
        cleanup();
        reject(signal.reason);
      }
      task.onmessage = ({ data }: MessageEvent<PredictionResponse>) => {
        cleanup();
        if ("mode" in data) resolve(data.mode);
        else reject(new Error(data.error));
      };
      task.onerror = () => {
        cleanup();
        task.terminate();
        worker.current = null;
        reject(new Error("判定を開始できませんでした。音源を選び直してください。"));
      };
      signal.addEventListener("abort", abort, { once: true });
      try {
        task.postMessage(waveform, [waveform.buffer]);
      } catch (error) {
        cleanup();
        reject(error);
      }
    });
  }

  async function addFiles(files: File[]) {
    if (files.length === 0 || batch.current) return;
    const controller = new AbortController();
    const { signal } = controller;
    batch.current = controller;
    const added = files.map((file) => ({ id: nextId.current++, name: file.name, status: "pending" as const }));
    setEntries((current) => [...current, ...added]);

    try {
      for (const [index, file] of files.entries()) {
        if (signal.aborted) return;
        const { id, name } = added[index];
        let result: Evaluation;
        try {
          const waveform = await decode(file);
          if (signal.aborted) return;
          const predicted = await requestPrediction(waveform, signal);
          result = { id, name, status: "ready", predicted, actual: null };
        } catch (error) {
          const message = error instanceof Error ? error.message : "音源を判定できませんでした。";
          result = { id, name, status: "error", message };
        }
        if (signal.aborted) return;
        setEntries((current) => current.map((entry) => entry.id === id ? result : entry));
      }
    } finally {
      if (batch.current === controller) batch.current = null;
    }
  }

  function answer(id: number, actual: Mode | null) {
    setEntries((current) => current.map((entry) => entry.id === id && entry.status === "ready" ? { ...entry, actual } : entry));
  }

  return (
    <section id="local-audio" className="panel local-audio" aria-labelledby="local-audio-title">
      <div className="local-audio-header">
        <div>
          <h2 id="local-audio-title">手元の音源を評価</h2>
          <p className="secondary">AIの判定が出たら、曲ごとに正解の調を入力できます。</p>
        </div>
        <div className="local-score" aria-live="polite">
          <span className="secondary">正答率</span>
          <strong>{accuracy}</strong>
          <span className="secondary">{correct} / {answered} 曲</span>
        </div>
      </div>
      <label className="file-picker">
        <span>音声ファイル</span>
        <input
          type="file"
          accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.opus"
          multiple
          disabled={pending}
          onChange={(event) => {
            const files = Array.from(event.currentTarget.files ?? []);
            event.currentTarget.value = "";
            void addFiles(files);
          }}
        />
      </label>
      <p className="secondary local-note">音源はブラウザ内で処理し、正解の入力は採点に使います。</p>
      {pending && <p className="local-note secondary" role="status">音源を判定中…</p>}
      {entries.length > 0 && (
        <div className="table-scroll">
          <table className="audio-table">
            <thead><tr><th scope="col">音源</th><th scope="col">AIの判定</th><th scope="col">正解の調</th><th scope="col">結果</th><th scope="col">操作</th></tr></thead>
            <tbody>{entries.map((entry) => (
              <tr key={entry.id}>
                <td className="audio-filename">{entry.name}</td>
                <td>
                  {entry.status === "ready" ? modeLabel[entry.predicted]
                    : entry.status === "pending" ? "判定待ち" : <span className="audio-file-error">{entry.message}</span>}
                </td>
                <td>{entry.status === "ready" && (
                  <select
                    aria-label={`${entry.name}の正解`}
                    value={entry.actual ?? ""}
                    onChange={(event) => {
                      const mode = event.currentTarget.value;
                      answer(entry.id, mode === "major" || mode === "minor" ? mode : null);
                    }}
                  >
                    <option value="">未入力</option>
                    <option value="major">長調</option>
                    <option value="minor">短調</option>
                  </select>
                )}</td>
                <td>{entry.status === "ready" && entry.actual !== null && (
                  entry.predicted === entry.actual ? <span className="correct">正解</span> : <span className="incorrect">不正解</span>
                )}</td>
                <td>{entry.status !== "pending" && (
                  <button className="row-button" type="button" aria-label={`${entry.name}を削除`}
                    onClick={() => setEntries((current) => current.filter((item) => item.id !== entry.id))}>
                    削除
                  </button>
                )}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
    </section>
  );
}
