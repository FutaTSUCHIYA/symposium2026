import re
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from whisper.tokenizer import get_tokenizer

from config import INPUT_DIR, CSV_TYPE, CHUNK_LENGTH, FRAMES_PER_SECOND, WITH_TIMESTAMP_TOKENS, WITH_SPEAKER_TOKENS

class CEJCDataset(Dataset):
    def __init__(self):
        self.data_dir = Path(INPUT_DIR)
        self.tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")
        self.window_size = CHUNK_LENGTH
        self.frames_per_sec = FRAMES_PER_SECOND
        
        self.chunks = []
        
        # 1. ディレクトリ内のCSVファイルを走査して、30秒ごとのチャンク一覧を作る
        csv_files = sorted(list(self.data_dir.glob(f"*-{CSV_TYPE}.csv")))
        
        for csv_path in csv_files:
            # 対応する巨大Tensorのパスを特定
            conversation_id = re.sub(f"-{CSV_TYPE}.csv", "", csv_path.stem)
            mel_path = csv_path.parent / f"{conversation_id}_mel.pt"
            embeddings_path = csv_path.parent / f"{conversation_id}_embeddings.pt"
            if not mel_path.exists() or not embeddings_path.exists():
                continue
                
            df = pd.read_csv(csv_path)

            total_duration = df["endTime"].max()
            for start_sec in range(0, total_duration, self.window_size):
                end_sec = start_sec + self.window_size
                
                # この30秒の枠内に入っている発話エントリをフィルタリング
                # (ここでは発話の開始時間 startTime を基準にします)
                matched_entries = df[(df["startTime"] >= start_sec) & (df["startTime"] < end_sec)]
                
                # もしこの30秒間に誰も何も喋っていなければ、学習データとして無駄なのでスキップ
                if len(matched_entries) == 0:
                    continue
                    
                # チャンクのメタ情報をリストに記録（この時点ではまだ重いTensorはロードしない！）
                self.chunks.append({
                    "mel_path": mel_path,
                    "embeddings_path": embeddings_path,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "entries": matched_entries.to_dict("records")
                })

    def __len__(self):
        # 全ての音声ファイルの「30秒チャンク」の総数が、このデータセットのサイズになる
        return len(self.chunks)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        
        # 1. 音声特徴量のスライス
        mel = torch.load(chunk["mel_path"], map_location="cpu")                 # (128, T)
        embeddings = torch.load(chunk["embeddings_path"], map_location="cpu")   # (T, 256)
        start_frame = int(chunk["start_sec"] * self.frames_per_sec)
        end_frame = int(chunk["end_sec"] * self.frames_per_sec)
        mel_chunked = mel[:, start_frame:end_frame]
        embeddings_chunked = embeddings[start_frame:end_frame, :]

        full_tokens = [
            self.tokenizer.sot,
            self.tokenizer.special_tokens["<|ja|>"],
            self.tokenizer.transcribe,
        ]

        if WITH_TIMESTAMP_TOKENS:
            # 2. タイムスタンプトークンの生成ロジック
            ts_begin = self.tokenizer.timestamp_begin
            chunk_start = chunk["start_sec"]
            prev_start_id = -1  # トークン外の値で初期化
            prev_end_id = -1

            # 3. 30秒枠内の各発話をループして、タイムスタンプで挟みながら結合
            for row in chunk["entries"]:
                # 絶対時間から相対時間に変換
                start_rel = row["startTime"] - chunk_start
                end_rel = row["endTime"] - chunk_start
                
                # 30秒の枠からはみ出さないようにガード（クリッピング）
                start_rel = max(0.0, min(30.0, start_rel))
                end_rel = max(0.0, min(30.0, end_rel))
                
                # 秒数をWhisperのトークンID（0.02秒刻み）に変換
                start_ts_id = ts_begin + int(round(start_rel / 0.02))
                end_ts_id = ts_begin + int(round(end_rel / 0.02))
                
                # タイムスタンプトークンの完全な重複を避ける
                if start_ts_id == prev_start_id:
                    start_ts_id += 1
                if end_ts_id == prev_end_id:
                    end_ts_id += 1

                # 文字列をトークン化
                text_tokens = self.tokenizer.encode(row["text"])
                
                # [開始時間] [テキスト] [終了時間] の順番でリストに追加していく
                full_tokens.append(start_ts_id)
                full_tokens.extend(text_tokens)
                full_tokens.append(end_ts_id)

                prev_start_id = start_ts_id
                prev_end_id = end_ts_id

        else:
            full_tokens.append(self.tokenizer.no_timestamps)
            for row in chunk["entries"]:
                text_tokens = self.tokenizer.encode(row["text"])
                full_tokens.extend(text_tokens)
            
        full_tokens.append(self.tokenizer.eot)
        labels_tensor = torch.tensor(full_tokens, dtype=torch.long)
        
        return mel_chunked, embeddings_chunked, labels_tensor