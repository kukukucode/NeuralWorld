"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { modes, renderPhrase, sampleRate, type Mode } from "../lib/audio";
import { holdout, holdoutCount, keyNames, practiceCount, type Results, type WorkerResponse } from "../lib/experiment";
import LocalAudioEvaluation from "./local-audio-evaluation";

const modeLabel: Record<Mode, string> = { major: "長調", minor: "短調" };
type Track = Mode | "melody";
type Progress = Extract<WorkerResponse, { type: "progress" }>;

function Waveform({ samples }: { samples: Float32Array }) {
  const peaks = useMemo(() => {
    const columns = 48;
    return Array.from({ length: columns }, (_, column) => {
      let peak = 0;
      const start = Math.floor((column * samples.length) / columns);
      const end = Math.floor(((column + 1) * samples.length) / columns);
      for (let i = start; i < end; i++) peak = Math.max(peak, Math.abs(samples[i]));
      return Math.min(1, peak * 1.55);
    });
  }, [samples]);
  return (
    <div className="waveform" aria-hidden="true">
      {peaks.map((peak, i) => <span key={i} style={{ height: `${Math.max(8, peak * 100)}%` }} />)}
    </div>
  );
}

function usePlayback() {
  const context = useRef<AudioContext | null>(null);
  const source = useRef<AudioBufferSourceNode | null>(null);
  const request = useRef(0);
  const [active, setActive] = useState<Track | null>(null);
  const [error, setError] = useState("");

  function stop() {
    request.current++;
    source.current?.stop();
    source.current = null;
    setActive(null);
  }

  async function play(track: Track, samples: Float32Array<ArrayBuffer>) {
    stop();
    setError("");
    if (track === active) return;
    const id = request.current;
    try {
      context.current ??= new AudioContext();
      const engine = context.current;
      if (engine.state !== "running") await engine.resume();
      if (id !== request.current) return;
      const buffer = engine.createBuffer(1, samples.length, sampleRate);
      buffer.copyToChannel(samples, 0);
      const player = engine.createBufferSource();
      player.buffer = buffer;
      player.connect(engine.destination);
      player.onended = () => {
        player.disconnect();
        if (source.current === player) {
          source.current = null;
          setActive(null);
        }
      };
      player.start();
      source.current = player;
      setActive(track);
    } catch {
      if (id === request.current) setError("音声を再生できませんでした。もう一度再生を押してください。");
    }
  }

  useEffect(() => () => {
    request.current++;
    const engine = context.current;
    context.current = null;
    if (engine && engine.state !== "closed") void engine.close().catch(() => {});
  }, []);

  return { active, error, play, stop };
}

export default function TonalityLab() {
  const [phraseName, setPhraseName] = useState(holdout.phrases[0].name);
  const [key, setKey] = useState(holdout.keys[0]);
  const [results, setResults] = useState<Results | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [error, setError] = useState("");
  const worker = useRef<Worker | null>(null);
  const playback = usePlayback();
  const phrase = holdout.phrases.find((item) => item.name === phraseName)!;
  const selection = results?.rows.find((row) => row.phrase === phraseName && row.key === key);
  const clips = useMemo(() => ({
    major: renderPhrase(phrase, key, "major"),
    minor: renderPhrase(phrase, key, "minor"),
    melody: renderPhrase(phrase, key, "major", false),
  }), [phrase, key]);

  useEffect(() => () => { worker.current?.terminate(); }, []);

  function select(name: string, root: number) {
    playback.stop();
    setPhraseName(name);
    setKey(root);
  }

  function finish() {
    worker.current?.terminate();
    worker.current = null;
    setProgress(null);
  }

  function run() {
    if (worker.current) return;
    setResults(null);
    setError("");
    setProgress({ type: "progress", phase: "practice", done: 0, total: practiceCount });
    try {
      const task = new Worker(new URL("../lib/tonality.worker.ts", import.meta.url), { type: "module" });
      worker.current = task;
      task.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
        if (data.type === "progress") {
          setProgress(data);
          return;
        }
        if (data.type === "result") setResults(data.results);
        else setError(data.message);
        finish();
      };
      task.onerror = () => {
        setError("判定を開始できませんでした。もう一度試してください。");
        finish();
      };
      task.postMessage("run");
    } catch {
      setError("判定を開始できませんでした。もう一度試してください。");
      finish();
    }
  }

  const accuracy = results ? Math.round((results.correct / holdoutCount) * 100) : null;
  const melodyAccuracy = results ? Math.round((results.melodyCorrect / holdoutCount) * 100) : null;
  return (
    <>
      <header className="topbar">
        <div className="shell brand">
          <span className="brand-icon" aria-hidden="true"><i /><i /><i /></span>NeuralWorld
          <a className="local-jump" href="#local-audio">手元の音源を評価</a>
        </div>
      </header>
      <main className="shell">
        <section className="heading">
          <h1>長調と短調を聴き分ける</h1>
          <p>同じ旋律を2つの和声で聴き比べ、初めての曲でAIが聞き分けられるか確かめます。</p>
        </section>
        <div className="dashboard">
          <section className="panel listening" aria-labelledby="listen-title">
            <div className="panel-heading">
              <h2 id="listen-title">音源を聴き比べる</h2>
              <span className="secondary">{phrase.bpm} BPM</span>
            </div>
            <div className="selectors">
              <label>評価曲
                <select value={phraseName} onChange={(event) => select(event.target.value, key)}>
                  {holdout.phrases.map((item) => <option key={item.name} value={item.name}>{item.name}</option>)}
                </select>
              </label>
              <label>主音
                <select value={key} onChange={(event) => select(phraseName, Number(event.target.value))}>
                  {holdout.keys.map((root) => <option key={root} value={root}>{keyNames[root]}</option>)}
                </select>
              </label>
            </div>
            <div className="tracks">
              {modes.map((mode) => (
                <div className={`track ${mode}`} key={mode}>
                  <div className="track-heading"><h3>{modeLabel[mode]}</h3><span>{(clips[mode].length / sampleRate).toFixed(1)} 秒</span></div>
                  <Waveform samples={clips[mode]} />
                  <button className="track-play" type="button" onClick={() => void playback.play(mode, clips[mode])}>
                    <span className={playback.active === mode ? "stop-icon" : "play-icon"} aria-hidden="true" />
                    {modeLabel[mode]}を{playback.active === mode ? "停止" : "再生"}
                  </button>
                  <p className="prediction">AIの判定 <strong>{selection ? modeLabel[selection[mode]] : "—"}</strong></p>
                </div>
              ))}
            </div>
            <div className="melody-control">
              <button className="quiet-button" type="button" onClick={() => void playback.play("melody", clips.melody)}>
                <span className={playback.active === "melody" ? "stop-icon" : "play-icon"} aria-hidden="true" />
                旋律だけを{playback.active === "melody" ? "停止" : "再生"}
              </button>
              {selection && <span className="secondary">AIの判定 {modeLabel[selection.melody]}</span>}
            </div>
            {playback.error && <p className="error" role="alert">{playback.error}</p>}
          </section>
          <aside className="panel stats" aria-labelledby="evaluation-title">
            <h2 id="evaluation-title">AIの判定結果</h2>
            <div className="score" aria-live="polite">
              <span className="secondary">未学習の曲の正答率</span>
              <strong>{accuracy === null ? "—" : `${accuracy}%`}</strong>
              <span className="secondary">{results ? `${results.correct} / ${holdoutCount} 音源` : `評価音源 ${holdoutCount} 件`}</span>
            </div>
            <dl className="metrics">
              <div><dt>長調・短調とも正解</dt><dd>{results ? `${results.bothCorrect} / ${results.rows.length} 組` : "—"}</dd></div>
              <div><dt>旋律のみの正答率</dt><dd>{melodyAccuracy === null ? "—" : `${melodyAccuracy}%`}</dd></div>
            </dl>
            <button type="button" className="run" disabled={progress !== null} onClick={run}>
              {progress ? "判定中…" : results ? "判定をやり直す" : "学習と判定を実行"}
            </button>
            {progress && (
              <label className="progress">
                {progress.phase === "practice" ? "練習用の音源を学習中" : "未学習の曲を判定中"}
                <progress value={progress.done} max={progress.total} />
              </label>
            )}
            {error && <p className="error" role="alert">{error}</p>}
            <p className="experiment-note">練習は{practiceCount}音源。評価には別の旋律と主音を使います。</p>
          </aside>
        </div>
        <LocalAudioEvaluation />
        {results && (
          <section className="panel results" aria-labelledby="details-title">
            <h2 id="details-title">評価曲ごとの判定</h2>
            <div className="table-scroll">
              <table>
                <thead><tr><th scope="col">評価曲</th><th scope="col">主音</th><th scope="col">長調版</th><th scope="col">短調版</th></tr></thead>
                <tbody>{results.rows.map((row) => (
                  <tr key={`${row.phrase}-${row.key}`} data-selected={row === selection}>
                    <td><button className="row-button" type="button" aria-label={`${row.phrase} ${keyNames[row.key]}を選ぶ`} onClick={() => select(row.phrase, row.key)}>{row.phrase}</button></td>
                    <td>{keyNames[row.key]}</td>
                    <td className={row.major === "major" ? "correct" : "incorrect"}>{modeLabel[row.major]}</td>
                    <td className={row.minor === "minor" ? "correct" : "incorrect"}>{modeLabel[row.minor]}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          </section>
        )}
      </main>
    </>
  );
}
