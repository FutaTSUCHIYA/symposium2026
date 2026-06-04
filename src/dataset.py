import re
from pathlib import Path
import math
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader, Subset
from whisper.tokenizer import get_tokenizer

from src.config import (
	BATCH_SIZE,
	NUM_WORKERS,
	CSV_TYPE,
	CHUNK_LENGTH,
	N_TEXT_CTX,
	WITH_TIMESTAMP_TOKENS,
	WITH_SPEAKER_TOKENS,
)

_CHUNK_MEL_RE = re.compile(r"^([A-Z]\d+_\d+[a-z]?)_(\d+)_mel\.pt$")

def _build_full_tokens(entries: list[dict], start_sec: int) -> list[int]:
	tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")
	full_tokens = [
		tokenizer.sot,
		tokenizer.special_tokens["<|ja|>"],
		tokenizer.transcribe,
	]
	if WITH_TIMESTAMP_TOKENS:
		ts_begin = tokenizer.timestamp_begin
		chunk_start = start_sec
		prev_start_id = -1
		prev_end_id = -1

		for row in entries:
			start_rel = row["startTime"] - chunk_start
			end_rel = row["endTime"] - chunk_start

			start_rel = max(0.0, min(CHUNK_LENGTH, start_rel))
			end_rel = max(0.0, min(CHUNK_LENGTH, end_rel))

			start_ts_id = ts_begin + int(round(start_rel / 0.02))
			end_ts_id = ts_begin + int(round(end_rel / 0.02))

			if start_ts_id == prev_start_id:
				start_ts_id += 1
			if end_ts_id == prev_end_id:
				end_ts_id += 1

			if not isinstance(row["text"], str):
				text = "" if pd.isna(row["text"]) else str(row["text"])
			else:
				text = row["text"]
			if not text.strip():
				continue
			text_tokens = tokenizer.encode(text)

			full_tokens.append(start_ts_id)
			full_tokens.extend(text_tokens)
			full_tokens.append(end_ts_id)

			prev_start_id = start_ts_id
			prev_end_id = end_ts_id

	else:
		full_tokens.append(tokenizer.no_timestamps)
		for row in entries:
			if not isinstance(row["text"], str):
				text = "" if pd.isna(row["text"]) else str(row["text"])
			else:
				text = row["text"]
			if not text.strip():
				continue
			full_tokens.extend(tokenizer.encode(text))

	full_tokens.append(tokenizer.eot)

	return full_tokens

class CEJCDataset(Dataset):
	def __init__(self, data_dir: str | Path = "./data/input/CEJC/train"):
		self.data_dir = Path(data_dir)
		self.tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")
		self.window_size = CHUNK_LENGTH

		self.chunks = []
		self._df_cache: dict[str, pd.DataFrame] = {}

		csv_by_convo: dict[str, Path] = {}
		for csv_path in sorted(self.data_dir.glob(f"*-{CSV_TYPE}.csv")):
			conversation_id = csv_path.stem.split("-")[0]
			csv_by_convo[conversation_id] = csv_path

		for mel_path in sorted(self.data_dir.glob("*_mel.pt")):
			match = _CHUNK_MEL_RE.match(mel_path.name)
			if not match:
				continue

			conversation_id = match.group(1)
			start_sec = int(match.group(2))
			end_sec = start_sec + self.window_size

			csv_path = csv_by_convo.get(conversation_id)
			if csv_path is None:
				continue

			embeddings_path = self.data_dir / f"{conversation_id}_{start_sec}_embeddings.pt"
			if not embeddings_path.exists():
				continue

			if conversation_id not in self._df_cache:
				self._df_cache[conversation_id] = pd.read_csv(csv_path, keep_default_na=False)

			df = self._df_cache[conversation_id]
			matched_entries = df[(df["startTime"] >= start_sec) & (df["startTime"] < end_sec)]
			if len(matched_entries) == 0:
				continue

			full_tokens = _build_full_tokens(matched_entries.to_dict("records"), start_sec)
			if len(full_tokens) > N_TEXT_CTX:
				continue

			self.chunks.append({
				"conversation_id": conversation_id,
				"mel_path": mel_path,
				"embeddings_path": embeddings_path,
				"start_sec": start_sec,
				"end_sec": end_sec,
				"entries": matched_entries.to_dict("records"),
			})

	def __len__(self):
		return len(self.chunks)

	def __getitem__(self, idx):
		"""
		Returns:
			conversation_id: str (ex: "C002_006a")
			start_sec: int (ex: 60)
			mel_chunked: torch.Tensor (128, 3000)
			embeddings_chunked: torch.Tensor (3000, 256)
			labels_tensor: torch.Tensor
		"""
		chunk = self.chunks[idx]

		conversation_id = chunk["conversation_id"]
		start_sec = chunk["start_sec"]
		mel_chunked = torch.load(chunk["mel_path"], map_location="cpu")
		embeddings_chunked = torch.load(chunk["embeddings_path"], map_location="cpu")
		full_tokens = _build_full_tokens(chunk["entries"], chunk["start_sec"])
		labels_tensor = torch.tensor(full_tokens, dtype=torch.long)

		return conversation_id, start_sec, mel_chunked, embeddings_chunked, labels_tensor


def collate_fn(batch: list[tuple[str, int, torch.Tensor, torch.Tensor, torch.Tensor]]) -> tuple[list[str], list[int], torch.Tensor, torch.Tensor, torch.Tensor]:
	conversation_ids = [item[0] for item in batch]
	start_secs = [item[1] for item in batch]
	mel_chunks = [item[2] for item in batch]
	embeddings_chunks = [item[3] for item in batch]
	labels = [item[4] for item in batch]

	mel_chunks_batch = torch.stack(mel_chunks, dim=0)
	embeddings_chunks_batch = torch.stack(embeddings_chunks, dim=0)
	labels_batch = pad_sequence(labels, batch_first=True, padding_value=-100)

	return conversation_ids, start_secs, mel_chunks_batch, embeddings_chunks_batch, labels_batch


def get_dataloaders(
	input_dir: str | Path = "./data/input/CEJC/train",
	batch_size=BATCH_SIZE,
	num_workers=NUM_WORKERS,
	val_max_batches=None,
) -> tuple[DataLoader, DataLoader]:
	dataset = CEJCDataset(input_dir) # ファイル名昇順
	if val_max_batches is not None:
		# val_max_batches * batch_size 個のバッチを等間隔にサンプリング
		stride = math.floor(len(dataset) / val_max_batches * batch_size)
		# 先頭val_max_batches * batch_size 個をとるより多くの種類の会話を含むことを期待して、stride ごとにindexをとる
		indices = [i for i in range(stride - 1, len(dataset), stride)]
		dataset = Subset(dataset, indices)

	is_train = "train" in str(input_dir).lower()

	loader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=is_train,
		collate_fn=collate_fn,
		num_workers=num_workers,
		pin_memory=True,
	)

	return loader
