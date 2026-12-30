# NeuralWorld

ゲーム世界の変化をAIに学習させ、将来的に未来予測・行動計画・音楽表現へつなげる実験プロジェクトです。

**v0.5** では、学習したState World Modelの未来予測に合わせて、プレイ中のBGMが変わります。

## できること

- プレイヤー・壁・箱・ゴールのある2Dゲームをプレイ
- 同じseedと操作列から同じ結果を再現
- ゲームデータを生成し、PyTorchのMLPで次状態を学習・評価
- 操作列に沿って予測を繰り返す（Goal・壁は固定、Player・Boxを更新）
- 1・5・10・20・50ステップ後の誤差を測定し、グラフを保存
- Random Shootingで操作列を比較し、ゴールに近づく一手を選択
- 予測した衝突の兆候やゴールへの接近に合わせてBGMを変え、MIDIに書き出す

## セットアップ

Python 3.10以上が必要です。

```bash
python -m pip install -e ".[dev]"
```

## 実行

```bash
python -m game.play --seed 42              # ゲームをプレイ（矢印キー / WASD）
python -m experiments.one_step --regenerate # データ生成・学習・1-step評価
python -m experiments.rollout             # 連続予測の評価・グラフ生成
python -m experiments.planning            # AIの行動計画とランダム操作を比較
python -m game.play --seed 42 --music      # 予測に合わせて変化するBGM付きでプレイ
python -m experiments.music_prediction   # デモの曲を artifacts/v0.5/soundtrack.mid へ出力
pytest                                     # テスト
```

学習設定は `configs/state_mlp.toml`。学習結果は `artifacts/v0.2/`、連続予測の数値とグラフは `artifacts/v0.3/` に保存されます。初回は先に学習コマンドを実行してください。評価はテスト用エピソードの同じ開始地点を使い、最大512件（全件は `--max-windows 0`）で比較します。

`experiments.one_step` の実行ごとに、設定・seed・主要指標・時刻・gitコミットハッシュ（取得できた場合）が実験台帳 `artifacts/v0.2/experiment_log.jsonl` に1行ずつ追記されます（`--ledger` で保存先を変更できます）。読み戻しは `experiments.tracking.ExperimentLedger` / `load_records` を使います。また、`train_model` には任意の `checkpoint_path` / `resume_from` / `checkpoint_every_epochs` を渡せます。モデルだけでなく optimizer と RNG 状態まで保存する学習用チェックポイント（`models.checkpoint` の `save_training_checkpoint` / `load_training_checkpoint`）で、学習の途中再開に使えます。推論用の従来チェックポイント形式は変わりません。

- `checkpoint_path` を渡すと、既定では各 epoch の完了時（`checkpoint_every_epochs` で間隔を変更可能）と学習完了時に保存します。書き込みは一時ファイル経由の原子的置換なので、保存中の中断や失敗で直前の有効なチェックポイントは壊れません。プロセスが途中で止まった場合に復旧できるのは最後に保存が完了した epoch 境界までで、その次の未完了 epoch の進捗は失われます。
- `resume_from` では、チェックポイントに記録された学習設定と現在の `TrainingConfig` を照合します。`epochs` はチェックポイントの完了 epoch 以上へ延長できますが、学習率・weight decay・batch size・seed の変更は拒否します。optimizer の実効値は再開時に現在の設定へ揃え、その値を保存します。

行動計画では、観測した壁を避けたゴールまでの距離で予測を採点し、最初の一手を実行するたびに計画を立て直します。既存3マップで同じseedと手数上限を使い、ランダム操作と1・5・10手先の計画を比較します。到達率・成功時の平均手数・衝突率などは `artifacts/v0.4/metrics.json` に保存されます。

連続予測はPythonから使えます（先に上記の学習コマンドを実行）。

```python
import torch
from game import Action, NeuralWorldEnv
from models import rollout
from models.state_mlp import load_checkpoint

model, codec, _ = load_checkpoint("artifacts/v0.2/state_mlp.pt")
env = NeuralWorldEnv()
observation, _ = env.reset(seed=42)
state = torch.from_numpy(codec.encode(observation))
states = rollout(model, codec, state, [Action.RIGHT, Action.DOWN] * 5)
env.close()
# states: 初期状態を含む11状態。実環境ではなくモデル自身の予測を次の入力に使う。
```

BGMは学習済みモデルで3手先までを見ます。衝突しそうなときはテンポと緊張感を上げ、ゴールが近づくと解決へ向かう和音を使います。予測のばらつきでリズムも変わります。どちらのコマンドも `--music-rules` で設定を上書きできます（JSONの例 `{"danger_threshold": 0.6, "tension_bpm": 108}`）。

追加マップは `python -m game.play --layout maze --music` で遊べます。`maze` は壁を大きく迂回する迷路、`box-gate` は箱を押して通路を開くマップです。既存モデルでもBGMを再生でき、追加マップは既定の学習データに含まれません。

`python -m game.play --layout random-maze --music` は起動時に9×9の迷路を生成します。表示されたseedを `--seed 42` のように指定すると同じ迷路を再現でき、手動プレイでは `R` でその面をやり直せます。

`python -m game.play --layout random-box-maze --seed 42 --music` では、通路をふさぐ箱を押して道を開けます。`--layout random-box-puzzle` では箱が通路の手前にあり、開通までに3回押す必要があります。

`python -m game.play --layout switch-maze --seed 0 --music` では、オレンジの箱を紫のスイッチに載せると扉が開きます。箱を置いたまま扉を通り、緑のゴールを目指します。seedで2面の配置とその向きを選べます。スイッチ面の観戦には `python -m experiments.sound_comparison --watch --switch-maze` を使います。`game.play --watch` は壁が固定された面専用です。

`python -m game.play --watch --seed 42 --music` でAIの自動プレイを観戦できます。ウィンドウのタイトルに手数と操作が表示され、ゴールか手数上限で止まります。`Space` で一時停止・再開、`R` で再試行、`Esc` で終了します。ランダム迷路も選べますが、学習データにない面ではAIがゴールに着かない場合があります。

`python -m game.play --watch --layout random-maze --next-maze-on-best --music` でランダム迷路を観戦できます。観戦中の `R` は次のseedの迷路に切り替えます。最短手数でゴールすると約1.5秒後に自動で次の面へ進みます。最短手数とseedはウィンドウのタイトルに表示されます。

### 音ヒントの比較

`python -m experiments.sound_comparison --seed 42` で、同じ迷路を左右に並べて遊べます。矢印キーで移動、`Shift`＋矢印で移動前の試聴、`Tab` で操作する面を切り替えます。ゴールに近づく方向は長調のド・ミ・ソ、遠ざかる方向は短調のド・ミ♭・ソ、進めない方向は1オクターブ低い短調で鳴ります。ヒントの判定には迷路の最短距離を使います。

`C` で対照側を無音／同じ音に切り替え、`O` で開始側を変更、`B` で箱ゲートを切り替え、`N` で次のseed、`R` で同じ面をやり直します。どの操作も新しい比較を開始します。起動時なら `--box-gate`、`--control neutral`、`--first hint`、`--max-steps 100` で条件を選べます。箱ゲートでは箱押しも含めた最短手数で評価します。両方がゴールまたは手数上限に達すると、結果が `artifacts/sound_comparison/results.jsonl` に追記されます。同じ迷路を覚える影響を見るため、複数のseedで開始側を交互に変えて試せます。

`python -m experiments.sound_comparison --watch --box-gate --seed 42` では、左の学習済みモデルと、右の経路ヒント付きモデルが同じタイミングで1手ずつ進みます。左はプレイヤーと箱の位置ごとに試した方向を記録し、未探索の方向を優先します。行き止まりでは、通れると分かっている道を使って近くの未探索の分岐に戻ります。右はさらに最短距離が縮む方向のヒントを使います。画面の `Revisits` は、プレイヤーと箱が以前と同じ配置に戻った回数です。

観戦中は `Space` で両方を一時停止し、`Tab` で面を選んで矢印キーで操作できます。もう一度 `Space` で両方のAIを再開します。`R` で再試行、`N` で次の迷路、`B` で通常迷路・1回押しの箱ゲート・3回押しの箱パズル・スイッチ面を切り替えます。起動時なら `--box-puzzle` や `--switch-maze` で面を選べます。速度は `--step-ms 200` などで調整でき、結果は `artifacts/sound_comparison/ai_results.jsonl` に保存します。手動操作を挟んだ試行には `mixed_watch` と手動操作の回数を記録します。

スイッチ面の音ヒントは、箱を置く位置と扉の開閉を含めた最短手数で判定します。学習済みモデルは扉の開閉を予測できないため、スイッチ面では探索AIや音を学んだAIで観戦します。この面ではモデルの読み込みと結果ログへの記録を省きます。`B` で固定壁の9×9迷路に切り替えると、読み込めるモデルがあれば使い、なければ探索AIで続けます。

`python -m experiments.sound_comparison --watch --listen --switch-maze --seed 0` では、右AIが試聴音の波形と、練習迷路で実際に行動した結果の報酬を結び付けます。本番では音から候補を絞り、同じ評価の候補はランダムに選びます。ヒント音の生成には最短経路を使います。`--swap-tones` を足すと長調と短調を入れ替え、その音で練習してから観戦できます。

`--from-scratch` を足すと、起動時に設定画面が開きます。練習手数、迷路サイズと種類、移動間隔、seed、手数上限、長調と短調の入れ替えを変更できます。矢印キーまたは画面の `+` / `-` で調整し、`Enter` で音の記憶が空の状態から練習を始めます。練習中や観戦中は `F1` で設定を開き直せます。`Esc` で設定を取り消すと、そのまま続けられます。

練習では毎手、6種類の根音から選んだ和音が鳴ります。各方向の根音はそろえ、近づく・遠ざかる・進めないを長三和音・短三和音・減三和音で表します。AIは波形から音程差を取り出し、行動の報酬と結び付けます。グラフは、練習に出ない4種類の根音を使った8つの分岐で、1手でゴールを選ぶ確率です。

`Space` で一時停止、`R` で記憶を消してやり直し、練習が終わったら `Enter` で左右のAIを観戦します。右AIは練習に出ていない根音の音を使って進み、同点の方向はランダムに選びます。

`python -m experiments.sound_comparison --watch --listen --from-scratch --maze-size 25 --seed 0 --step-ms 120` では、25×25の迷路で64手練習します。ゴールの近くから始め、成功回数に応じて出発地点を最大4手先まで広げます。練習後は別の25×25の迷路を、左の音なし探索と右の音を学んだAIで比較します。スイッチや可動箱のパズルは9×9で遊べます。

### 曲の長調・短調を聞き分ける

`python -m experiments.tonality --wav-out artifacts/tonality` で、迷路を起動せずに音声の分類を試せます。練習6旋律から音の分布を学び、練習に出ない4旋律と4つの主音で評価します。長調版と短調版は旋律・テンポ・音色・最後の和音をそろえています。端末に正答率と、伴奏なしの比較結果が出ます。保存したWAVは聴き比べられます。

ブラウザ版は、NeuralWorldフォルダを開いたPowerShellで起動できます。

```powershell
npm.cmd --prefix web ci
npm.cmd --prefix web run dev
```

`http://localhost:3000` で評価曲を聴き比べ、**学習と判定を実行**で結果を表示します。Python版と同じ練習・評価データを使い、ブラウザ内で練習用の波形から判定器を作った後に、別の旋律と主音で評価します。データの分割が重複すると実験を停止します。

**手元の音源を評価**では、ブラウザが読み込めるWAVやMP3などのファイルを複数選べます。判定が出た曲の正解を入力すると、回答済みの曲だけで正答率を表示します。音源と正解の入力はページ内の評価に使い、判定器は同梱の練習用音源だけで作ります。

## 研究計画：自己主導探索と経験記憶（MIT Ekoの着想）

### 目的と研究上の位置づけ

MITの [Is this machine playing?（Eko）](https://arxiv.org/abs/2610.07130) は、明示的な達成目標を与えず、シミュレーション世界でエージェントに探索させた研究です。体験をエピソード記憶と意味記憶に保持し、探索経験のないエージェントとの課題比較や、記憶の一部を取り除く比較で知識の再利用を調べています（[研究サイト](https://machineplaying.org/)）。

NeuralWorldでは、島や3Dエンジンをすぐ移植するのではなく、既存の**決定的な2D環境とState World Modelを保持したまま**、次の循環を研究します。

`観察 → 自分で探索対象を選ぶ → 行動 → 予測と結果を比較 → 仮説・技術を記憶 → 別の課題で再利用`

自己主導探索・永続記憶は今後の研究計画です。v0.4ではWorld Modelを使った行動計画の基準としてRandom Shootingを実装しました。Ekoの外部記憶による経験学習と、NeuralWorldのMLPの重み更新による状態予測学習は区別して実装・評価します。

### 段階的な組み込み方

1. **v0.3系：予測の検証を先に整える。** 既存の `models/rollout.py` で、1-stepだけでなく複数ステップ後の位置誤差、衝突・箱操作時の失敗、合法なグリッド状態からの逸脱を測定する。既存の `game/physics.py` を真の遷移として比較し、予測を実環境の正解と混同しない。
2. **探索エージェントの最小実装。** 現在の `NeuralWorldEnv` に対して、ランダム行動を基準とし、未訪問状態・操作の多様性・予測改善量などで行動を選ぶ探索モードを別モジュールとして追加する。単なる予測誤差最大化は、学習不能な状態への固着を招き得るため、反復制限と探索予算を設ける。初期段階でLLMや3D化は必須としない。
3. **永続記憶を追加。** 行動・観測・予測・結果・シード・モデル版をエピソード記憶（JSONL）に記録し、再現できた法則や操作手順を意味記憶（Markdown）として抽出する。意味記憶には `hypothesis / verified / contradicted` のような状態と根拠となるエピソードIDを付け、誤った法則を修正できるようにする。実行ログは生成物としてGit管理対象から分離する。
4. **記憶を使った行動計画への拡張。** v0.4のRandom Shootingを基準に、保存した技術を検索して行動を比較する。予測が不確実、状態が不正、計算予算を超える場合は安全な既存方策へ戻す。提案を記録するだけの `shadow` モードから始め、効果を確認後にのみ行動へ反映する。
5. **環境拡張は最後に検討。** 現在の移動・箱・壁・ゴールで学習と再利用を確認してから、持つ・置く・組み合わせる・スイッチを操作するなどの行動を少しずつ追加する。MITのClawblox/3D世界への移行は、2Dでは検証できない研究課題が明確になった場合だけ判断する。

想定する新規コンポーネントは探索方策、経験ロガー、知識の検証・更新、記憶検索、計画器、評価ランナーです。具体的なファイル配置は実装時に決め、現段階では既存の `game/`、`data/`、`models/`、`experiments/` とテストを壊さないことを優先します。

### 評価と採用基準

| 比較条件 | 何を切り分けるか |
|---|---|
| ランダム探索・記憶なし | 最低限の基準 |
| 好奇心探索・記憶なし | 探索方策による差 |
| 好奇心探索・記憶あり | 記憶の追加価値 |
| 好奇心探索・記憶あり・モデル計画あり | 予測による計画の追加価値 |

探索ステップ数、観測できる情報、使用可能な行動、CPU時間の上限をそろえ、探索に使用していないマップ・シード・課題で比較します。ゴール到達率、操作成功率、必要行動数、複数ステップ予測誤差、記憶内容の再現率、CPU時間・メモリ使用量を記録します。さらに記憶を削除・破損させる比較を行い、成功が保存した知識に依存するかを確認します。改善が確認できない構成は採用せず、失敗結果も残します。

参考となる既存研究：[Curiosity-driven Exploration by Self-supervised Prediction（ICML 2017）](https://proceedings.mlr.press/v70/pathak17a.html)、[Plan2Explore（ICML 2020）](https://proceedings.mlr.press/v119/sekar20a.html)、[Go-Explore（Nature 2021）](https://doi.org/10.1038/s41586-020-03157-9)。それぞれの結果は当該論文の環境で得られたもので、NeuralWorldでの改善を保証するものではありません。
