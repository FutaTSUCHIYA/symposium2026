# AGENTS.md
**書き途中**

## Project Overview
- WhisperのEncoder/Decoder計算に話者埋め込み(Speaker Embedding)を追加入力することによる複数話者音声認識(MS-ASR)への対応についての研究
- 音声認識モデル: Whisper-large-v3
- 話者埋め込みモデル: pyannote/wespeaker-voxceleb-resnet34-LM
- フレームワーク: PyTorch

## Commands
- Install dependencies: `uv add`

## Code Style
- インデント: Tab

## Boundaries
- `.venv*` ファイルを変更・コミットしない
- 本番環境の設定ファイルを変更する場合は必ず確認を求める
