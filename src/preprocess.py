import os
import re
from typing import List
import unicodedata
import shutil
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import jiwer.transforms as tr
import torch
import soundfile as sf
from queue import Queue

from src.config import (
	CHUNK_LENGTH,
	DATASET_DIR,
	INPUT_DIR,
	SAMPLE_RATE,
)
from src.audio_utils import SpeakerEmbeddingExtractor, get_logmelspec_from_waveform, release_gpu_memory

'''
CEJC Dataset structure:
DATASET_DIR/
├── [speaker]/ (ex: C001)
│   ├── [conversation]/ (ex: C001_001)
│   │   ├── [conversation]_IC0A.wav (遠隔マイク)
│   │   ├── [conversation]_IC0B.wav (近接マイクの合成; IC0Aがない場合のみ存在)
│   │   ├── [conversation]-luu.csv (文字起こしデータ; 発話単位のエントリ)
│   │   ├── [conversation]-transUnit.csv (文字起こしデータ; luuよりも細かい単位のエントリ)
│   │   └── ... (その他のファイル)
│   └── ...
└── ...

*1つの[conversation]ディレクトリ内に、[conversation]a_, [conversation]b_, ...と複数のファイルが存在する場合がある。
*IC0A, IC0Bはステレオだが、whisper.load_audioもpyannote/wespeaker-voxceleb-resnet34-LMも内部でモノラル化が行われるため、そのまま渡してよい。
'''


def _conversation_id(audio_file: Path) -> str:
	return "_".join(audio_file.stem.split("_")[:-1])

def audio_path_dict() -> dict[str, Path]:
	"""
	DATASET_DIRを探索し、必要な音声ファイルのパスを辞書として返す。
	キーは conversation_id、値は audio_file のパス。
	"""
	audio_path_dict = {}
	for speaker_dir in sorted(Path(DATASET_DIR).glob("*")):
		if not speaker_dir.is_dir():
			continue
		for conversation_dir in sorted(speaker_dir.glob("*")):
			if not conversation_dir.is_dir():
				continue
			for audio_file in sorted(conversation_dir.glob("*.wav")):
				if audio_file.name.endswith("_IC0A.wav") or audio_file.name.endswith("_IC0B.wav"):
					conversation_id = _conversation_id(audio_file)
					audio_path_dict[conversation_id] = audio_file
	return audio_path_dict

def split_from_conversation_id(conversation_id: str) -> str | None:
	"""
	jsonファイルを探索し、conversation_idが含まれるsplit(train/valid/test)を返す。
	"""
	split_json_path = f"{INPUT_DIR}/cejc_split.json"
	with open(split_json_path, "r", encoding="utf-8") as f:
		cejc_split = json.load(f)
	for split in ["train", "valid", "test"]:
		if conversation_id in cejc_split["splits"][split]["conversations"]:
			return split
	return None


def copy_csv_files() -> None:
	"""
	DATASET_DIR内のすべての luu.csv と transUnit.csv をINPUT_DIRにコピーする。(splitなし)
	"""
	for speaker_dir in Path(DATASET_DIR).glob("*"):
		if not speaker_dir.is_dir():
			continue
		for conversation_dir in speaker_dir.glob("*"):
			if not conversation_dir.is_dir():
				continue
			for csv_file in conversation_dir.glob("*.csv"):
				if csv_file.name.endswith("-luu.csv"):
					shutil.copy(csv_file, os.path.join(INPUT_DIR, csv_file.name))
				elif csv_file.name.endswith("-transUnit.csv"):
					shutil.copy(csv_file, os.path.join(INPUT_DIR, csv_file.name))

def copy_csv_files_from_split() -> None:
	"""
	Splitsと対応する会話CSVのみをINPUT_DIRにコピーする。
	cejc_split.jsonを参照してtrain/valid/testごとにINPUT_DIR/{split}/に格納。
	"""
	import json

	split_json_path = Path("data/input/CEJC/cejc_split.json")
	with open(split_json_path, "r", encoding="utf-8") as f:
		cejc_split = json.load(f)

	for split in ["train", "valid", "test"]:
		split_info = cejc_split["splits"][split]
		conversations = split_info.get("conversations", [])
		out_split_dir = Path(INPUT_DIR) / split
		out_split_dir.mkdir(parents=True, exist_ok=True)

		for convo_id in conversations:
			# 探索パス例: {DATASET_DIR}/Cxxx/Cxxx_xxx/Cxxx_xxx-*-transUnit.csv など
			csv_candidates = list(Path(DATASET_DIR).glob(f"C*/{convo_id}/*{convo_id}-*.csv"))
			if not csv_candidates:
				continue
			for csv_file in csv_candidates:
				out_name = csv_file.name
				out_path = out_split_dir / out_name
				shutil.copy(csv_file, out_path)


def _sub_innermost(s: str, pattern: str, repl) -> str:
	"""ネストした (…) があるとき、内側のタグから順に置換する。"""
	prev = None
	while prev != s:
		prev = s
		s = re.sub(pattern, repl, s)
	return s


def _remove_paren_tag(s: str, letters: str) -> str:
	"""(X …) を削除。letters はタグ1文字の集合（例: "DFI"）。"""
	escaped = re.escape(letters)
	return _sub_innermost(s, rf"\([{escaped}] [^()]*\)", "")


def _extract_paren_tag(s: str, letters: str) -> str:
	"""(X …) の内側だけ残す。letters はタグ1文字の集合。"""
	escaped = re.escape(letters)
	return _sub_innermost(s, rf"\([{escaped}] ([^()]*)\)", r"\1")


def _poptag_lcsmox(match: re.Match[str]) -> str:
	content = match.group(2)
	return content.strip() if content is not None else ""


class RemovePunctuation(tr.AbstractTransform):
	"""
	Whisperにおいてよく出力される記号(、。?)の除去を行うtransformクラス
	"""
	def process_string(self, s: str):
		return re.sub(r"[、。?]", "", s)
	
	def process_list(self, inp: List[str]):
		return [re.sub(r"[、。?]", "", s) for s in inp]

class NFKC(tr.AbstractTransform):
	"""
	NFKC変換を行うtransformクラス
	"""
	def process_string(self, s: str):
		return unicodedata.normalize('NFKC', s)
	
	def process_list(self, inp: List[str]):
		return [unicodedata.normalize('NFKC', s) for s in inp]

class RemoveTag(tr.AbstractTransform):
	"""
	不要なタグを削除するtransformクラス
	例) : % + @ (＃ B R .) <>
	タグの用例は https://www2.ninjal.ac.jp/conversation/cejc/transcript.html を参照
	"""
	def process_string(self, s: str):
		s = re.sub(r':', '', s)
		s = re.sub(r'%', '', s)
		s = re.sub(r'\+', '', s)
		s = re.sub(r'@.*', '', s)
		s = re.sub(r'＃+', '', s)
		s = _remove_paren_tag(s, "BR")
		s = _sub_innermost(s, r'\(\d+\.\d+\)', '')
		s = re.sub(r'<[^>]*>', '', s)
		return s
	
	def process_list(self, inp: List[str]):
		return [self.process_string(s) for s in inp]

class FillerSkip(tr.AbstractTransform):
	"""
	(F あー)などのフィラーを除外するtransformクラス
	タグの用例は https://www2.ninjal.ac.jp/conversation/cejc/transcript.html を参照
	"""
	def process_string(self, s: str):
		return _remove_paren_tag(s, "DFI")
	
	def process_list(self, inp: List[str]):
		return [self.process_string(s) for s in inp]

class FillerInclude(tr.AbstractTransform):
	"""
	(F あー)などのフィラーを含めるtransformクラス
	タグの用例は https://www2.ninjal.ac.jp/conversation/cejc/transcript.html を参照
	"""
	def process_string(self, s: str):
		return _extract_paren_tag(s, "DFI")
	
	def process_list(self, inp: List[str]):
		return [self.process_string(s) for s in inp]

class PopTag(tr.AbstractTransform):
	"""
	タグの中身を取り出すtransformクラス
	タグの用例は https://www2.ninjal.ac.jp/conversation/cejc/transcript.html を参照
	"""
	def process_string(self, s: str):
		# パイプ付きタグは内側から処理（右側・左側の採用ルールは CEJC 凡例に準拠）
		s = _sub_innermost(s, r'\([WK] [^()|]*\|([^()]*)\)', r'\1')
		s = _sub_innermost(s, r'\([YG] ([^()|]*)\|[^()]*\)', r'\1')
		s = _sub_innermost(s, r'\([U] ([^()/]*)(?:/[^()]*)?\)', r'\1')
		s = _sub_innermost(s, r'\(([LCSMOX])(?: ([^()]*))?\)', _poptag_lcsmox)
		return s
	
	def process_list(self, inp: List[str]):
		return [self.process_string(s) for s in inp]

FILLER_SKIP = tr.Compose(
	[
		tr.Strip(),
		RemoveTag(),
		FillerSkip(),
		PopTag(),
		RemovePunctuation(),
		NFKC(),
		tr.Strip(),
	]
)

FILLER_INCLUDE = tr.Compose(
	[
		tr.Strip(),
		RemoveTag(),
		FillerInclude(),
		PopTag(),
		RemovePunctuation(),
		NFKC(),
		tr.Strip(),
	]
)


def normalize_csv_file(csv_file: Path) -> None:
	# Shift-JIS で開き、UTF-8 で保存
	df = pd.read_csv(csv_file, encoding="cp932")
	df['text'] = FILLER_SKIP(df['text'].tolist())
	df['text'] = df['text'].fillna("")
	df.to_csv(csv_file, index=False, encoding="utf-8")

def normalize_csv_files() -> None:
	for csv_file in Path(INPUT_DIR).rglob("*.csv"):
		normalize_csv_file(csv_file)

def fillna_csv_files() -> None:
	for csv_file in Path(INPUT_DIR).rglob("*.csv"):
		df = pd.read_csv(csv_file)
		df['text'] = df['text'].fillna("")
		df.to_csv(csv_file, index=False)


if __name__ == "__main__":
	audio_path_dict = audio_path_dict()
	extractor = SpeakerEmbeddingExtractor()
	chunk_samples = CHUNK_LENGTH * SAMPLE_RATE
	for conversation_id, audio_file in audio_path_dict.items():
		split = split_from_conversation_id(conversation_id)
		if split is None:
			raise ValueError(f"Conversation ID not found: {conversation_id}")
		start = 0
		n_read = chunk_samples
		while n_read == chunk_samples:
			start_sec = int(start / SAMPLE_RATE)
			if Path(f"./data/input/CEJC/{split}/{conversation_id}_{start_sec}_mel.pt").exists():
				start += chunk_samples
				continue
			audio, sr = sf.read(audio_file, start=start, frames=chunk_samples, dtype="float32")
			if sr != SAMPLE_RATE:
				raise ValueError(f"Sample rate mismatch: {sr} != {SAMPLE_RATE}")
			n_read = len(audio)
			if audio.ndim == 2:
				audio = np.mean(audio, axis=1)
			if n_read < chunk_samples:
				audio = np.pad(audio, (0, chunk_samples - n_read), mode="constant", constant_values=0.0)
			mel = get_logmelspec_from_waveform(audio)
			embeddings = extractor.from_waveform(audio, sr)
			torch.save(mel.cpu(), f"./data/input/CEJC/{split}/{conversation_id}_{start_sec}_mel.pt")
			torch.save(embeddings.cpu(), f"./data/input/CEJC/{split}/{conversation_id}_{start_sec}_embeddings.pt")
			start += chunk_samples