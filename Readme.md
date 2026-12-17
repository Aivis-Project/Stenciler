<!-- omit in toc -->
# Stenciler

[![ci](https://github.com/Aivis-Project/Stenciler/actions/workflows/ci.yml/badge.svg)](https://github.com/Aivis-Project/Stenciler/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](License.txt)

<img src="assets/timeline-editor.png" alt="Stenciler のタイムライン編集画面。話者A・話者B・話者C・その他の4トラックに音声波形が並び、手動確定リージョン、自動検出の提案リージョン、タグ付き発話が表示されている。" width="880"><br>

**長尺の対話音声やマルチスピーカー音源から、話者ごとの発話区間マスクを高速に作成・検収して切り出すブラウザベースの DAW 型アノテーションツール・Python ライブラリです。**

> [!NOTE]  
> Stenciler は Aivis Project の公式サポート対象の製品ではありません。

> [!IMPORTANT]  
> **最初から全区間を手作業で囲う必要も、不完全な自動話者分離の結果を1件ずつ手直しする必要もありません。**  
> 各話者の代表的な発話を2〜3箇所だけ手動で囲って「自動検出」を押すと、話者埋め込みの近傍投票と話者ダイアライゼーションを組み合わせた半教師ありアルゴリズムが、残りの発話区間と話者交代境界をまとめて提案します。人間が修正・確定した区間は次の自動検出で新たな手本（アンカー）になり、未編集の古い提案だけが最新の提案へ置き換わります。

- [特長](#特長)
- [動作環境とセットアップ](#動作環境とセットアップ)
- [基本的なワークフロー](#基本的なワークフロー)
- [キーボードショートカット](#キーボードショートカット)
- [Python ライブラリとしての利用](#python-ライブラリとしての利用)
- [開発](#開発)
- [ライセンス](#ライセンス)

## 特長

### 1. 「少数の手動アンカー ＋ 自動提案」を反復する半教師あり話者アノテーション

- **手動確定と自動提案の明確な区別**: 人間が作成・編集した確定リージョン（実線枠）と、自動検出が提案した未検収リージョン（破線枠）を区別します。境界の調整やタグ付けを行った提案リージョンはその場で確定リージョンへ昇格し、再度「自動検出」を実行しても人間が確認した区間は一切上書きされません。
- **無音を挟まない話者交代と未知話者の検出**: 1つの連続発話の中で話者が切り替わる箇所は音量の谷ごとの投票で自動分割し、登録済みのどの話者にも似ていない別の人物の声は話者ダイアライゼーションの区間単位で検知して赤破線枠（要確認）で表示します。
- **歌唱・音楽の誤検出を抑えた境界スナップ**: **FireRedAED** による音響イベント検出で発話・歌唱・音楽を識別し、無声子音の立ち上がりや語尾の余韻が切れないよう、発話境界を無音位置まで自動伸長し、そこをスナップ位置にします。

### 2. 聞き取りやすさと学習データの品質を両立する音声前処理

<img src="assets/start-screen.png" alt="Stenciler の開始画面。音声ファイルの前処理導線と、音声ファイル・プロジェクト JSON のドラッグ＆ドロップ選択枠を備えている。" width="840"><br>

- **連続発話区間ごとのラウドネス正規化（-16 LUFS）**: ファイル全体に一律のゲインを適用するのではなく、1秒以上の無音や非発話イベントで区切られた連続発話区間ごとに **-16 LUFS** へ正規化します。局所的な大声に引きずられず、小さな呟きや離れた話者の声も均一な音量で聞き取れます。
- **語尾の余韻やブレスを壊さない長い無音の短縮**: 長い無音区間（2.5 秒以上）を短縮する際、検出境界で機械的に切断せず、実際に無音レベルまで落ちている中央部分だけを除去して前後の余韻を自然に保持します。

### 3. 他話者との声かぶり（オーバーラップ）自動分類付き FLAC 書き出し

<img src="assets/export-dialog.png" alt="Stenciler の音声書き出しダイアログ。書き出しモード、16bit/24bit 選択、話者・タグ別の2段チェックボックスツリー、他話者との重なりなし・重なりあり件数がリアルタイム集計されている。" width="840"><br>

- **重なりなし（`clean`）と重なりあり（`overlapped`）の自動仕分け**: 全トラック（特定の人物に属さないガヤや背景声をマスクする「その他」トラックを含む）のリージョン交差から、単独発話と他話者の声が重なった発話を自動で別フォルダへ分類します。交差区間と重複率を記録した `manifest.json` もあわせて ZIP に含まれます。
- **話者・タグ別の2段フィルタと3つの書き出しモード**: 「笑い」「吐息」「ささやき」などの任意タグを話者ごとに定義でき、「話者Aの通常発話だけ」「特定タグだけ」をワンクリックで絞り込んで FLAC（16bit / 24bit）として出力できます。

## 動作環境とセットアップ

**Python 3.13（`uv` 管理）および Chromium 系デスクトップブラウザ（Google Chrome・Microsoft Edge など）で動作します。**

- フロントエンドのビルド成果物（`stenciler-client/dist/`）をリポジトリに同梱しているため、利用時に Node.js や `yarn` をインストールする必要はありません。
- 推論処理は **NVIDIA GPU (CUDA)**・**Apple Silicon (MPS)**・**CPU** のすべてに対応しています。`uv sync` を実行すると、Windows x64 と Linux x64 では CUDA 13.0 版の PyTorch が自動で導入されます（長尺音声のイベント検出と話者埋め込み抽出には NVIDIA GPU を推奨します）。

### インストールと起動

1. [uv](https://docs.astral.sh/uv/getting-started/installation/) を導入した環境でリポジトリをクローンし、依存関係を同期してサーバーを起動します。

```bash
git clone https://github.com/Aivis-Project/Stenciler.git
cd Stenciler
uv sync
uv run stenciler
```

2. Google Chrome または Microsoft Edge で `http://localhost:10401` を開きます。

ポート番号を変更する場合は `--port` を指定してください。

```bash
uv run stenciler --port 10411
```

> [!NOTE]  
> **初回実行時のモデル自動取得と対応ブラウザについて**  
> - 初回の音声読み込み時および自動検出時に、音響イベント検出モデル（FireRedAED / FireRedVAD）、話者埋め込みモデル（`anime-speaker-embedding`）、話者ダイアライゼーションモデル（`Nemotron-3-Diarization`）が Hugging Face Hub 等から自動取得されます。  
> - Web Audio API による高速デコード等を活用しているため、Firefox・Safari・モバイルブラウザはサポート対象外です。  
> - LAN 内の別マシンから `http://<IPアドレス>:10401` で開いて利用することも可能です。なお、ブラウザの仕様上 `http://localhost` 以外の非 HTTPS 接続ではプロジェクトの上書き保存が毎回 JSON ファイルのダウンロードになり、倍速・スロー再生時に音程維持（AudioWorklet）が無効になります。リモートサーバー上で稼働させる場合は SSH ポートフォワーディング経由で `http://localhost:10401` として開くとすべての機能がそのまま利用できます。

## 基本的なワークフロー

1. **音声の前処理（推奨）**: 開始画面左側の「音声ファイルの前処理を行う」から元音声（FLAC / WAV / MP3）を指定すると、連続発話区間ごとの音量正規化（-16 LUFS）と長い無音の短縮を済ませた編集用 FLAC を生成・ダウンロードできます。
2. **プロジェクトの開始**: 前処理済みの音声ファイルを開始画面へドラッグ＆ドロップし、「新規プロジェクトで開始」（再開時は既存の `.stenciler.json` も一緒にドロップ）を選んで「エディタを開始」を押します。自動で発話・歌唱・音楽区間の検出が実行され、タイムラインが開きます。
3. **話者・タグの設定とアンカー作成**: 右上の「話者設定」で話者名・色・任意タグ（「笑い」「歌唱」など）や、背景のガヤをマスクするための「その他」トラックを設定します。各話者の声が単独でクリアに聞こえている発話を2〜3箇所ずつドラッグ（または再生中の数字キー `1`〜`9` の長押し）で囲みます。
4. **自動検出と検収ループ**: ヘッダーの「自動検出」を押すと、手動で囲った区間を手がかりに全トラックへ提案リージョンが配置されます。タイムラインを再生しながら誤った提案を削除・移動したり境界を調整したりしたうえで、必要に応じて再度「自動検出」を押すことで精度を段階的に高められます。
5. **保存と音声書き出し**: `Ctrl+S`（macOS は `Cmd+S`）でいつでも `.stenciler.json` に状態を保存できます。検収が完了したら「音声書き出し」から対象話者・タグ・分割モードを選んで ZIP を書き出します。

> [!TIP]  
> **書き出しモードの選び方**  
> - **区間ごとに分割（既定）**: 選択したリージョンごとに FLAC を切り出します。同一話者・同一タグで 0.5 秒以下の短い無音だけを挟んで隣接する区間は、元の間を保ったまま自動で1ファイルへ連結するため、音声合成の学習データ作成に適しています。  
> - **区間ごとに分割（厳密）**: 隣接区間をまとめず、タイムライン上の1リージョンにつき厳密に1つの FLAC ファイルを出力します。  
> - **話者ごとに連結**: 発話のまとまり同士の間に 1.5 秒の無音を挟み、話者ごとに1本の FLAC ファイルへ連結します。

## キーボードショートカット

| キー（Windows / Linux） | キー（macOS） | 動作 |
| --- | --- | --- |
| `Space` | `Space` | 再生 / 停止（停止すると再生開始位置へ戻る DAW 方式） |
| `Ctrl + Space` / `Alt + Space` | `Ctrl + Space` / `Option + Space` | その場で一時停止 / 再開 |
| `1` 〜 `9`（長押し） | `1` 〜 `9`（長押し） | 押している間、対応する番号の話者トラックにリージョンをリアルタイム作成 |
| `←` / `→`（長押し可） | `←` / `→`（長押し可） | 再生位置を連続シーク（`+ Ctrl/Cmd` で1秒、`+ Shift` で10秒、`+ Alt/Option` で30秒ジャンプ） |
| `+` / `-`（または `Ctrl + ホイール`） | `+` / `-`（または `Cmd + ホイール`） | タイムラインの水平ズーム |
| `Delete` / `Backspace` | `Delete` / `Cmd + Backspace` | 選択中のリージョンを削除 |
| `Ctrl + Z` / `Ctrl + Shift + Z` | `Cmd + Z` / `Cmd + Shift + Z` | 元に戻す（Undo） / やり直し（Redo） |
| `Ctrl + S` | `Cmd + S` | プロジェクト JSON を保存 |

## Python ライブラリとしての利用

**発話イベント検出・音声前処理・半教師あり話者割当・音量の谷での話者交代分割・未知話者判定の各アルゴリズムは、FastAPI サーバーを起動せずに `stenciler` パッケージから直接呼び出せます。**

`import stenciler` では Web サーバー層（`fastapi`・`uvicorn`）が読み込まれないため、外部のデータセット構築パイプラインに音声処理コアだけをライブラリとして組み込めます。

```python
from pathlib import Path
from stenciler import AudioEventDetection, AudioIO, RegionPayload, SpeakerAssignment

# 音声ファイルを読み込み、推論用の 16kHz モノラル波形へ変換する
audio_bytes = Path('dialogue.flac').read_bytes()
mono_audio, sample_rate = AudioIO.read_mono_from_bytes(audio_bytes)
model_audio = AudioIO.resample_for_model(mono_audio, sample_rate)

# 発話・歌唱・音楽イベントを検出する
segments = AudioEventDetection.detect_segments(model_audio, AudioIO.MODEL_SAMPLE_RATE_HZ)

# 手動アンカーを手がかりに、発話区間へ話者を割り当てる
anchor_regions = [
    RegionPayload(speaker_id='speaker_a', start_sec=0.60, end_sec=2.85),
    RegionPayload(speaker_id='speaker_b', start_sec=3.25, end_sec=5.70),
]
proposal = SpeakerAssignment.propose_regions(
    decision_audio=model_audio,
    anchor_regions=anchor_regions,
    audio_event_segments=segments,
)
for speaker_id, regions in proposal.regions_by_speaker.items():
    for region in regions:
        print(speaker_id, region.start_sec, region.end_sec, region.trust)
```

## 開発

### バックエンド (`stenciler/`)

```bash
uv sync
uv run task dev        # 自動リロード付き開発サーバー起動 (port 10401)
uv run task lint       # Ruff リンター + Pyright 型検査 (自動修正あり)
uv run task format     # Ruff フォーマッター
uv run task test       # pytest 単体テスト
```

### フロントエンド (`stenciler-client/`)

フロントエンドの UI を変更する場合のみ Node.js（20.19 以降）と `yarn` を使用します。

```bash
cd stenciler-client
yarn install
yarn dev               # Vite 開発サーバー起動 (port 10400 -> API は 10401 へプロキシ)
yarn lint              # ESLint + Stylelint
yarn typecheck         # TypeScript 型検査
yarn build             # 配信用ビルドを stenciler-client/dist/ へ出力
```

## ライセンス

[MIT License](License.txt)
