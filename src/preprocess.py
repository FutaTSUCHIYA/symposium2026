import os
import re
from typing import List
import unicodedata
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import Generator
from pathlib import Path
import numpy as np
import pandas as pd
import jiwer.transforms as tr
import torch

from src.config import (
	CHUNK_FRAMES,
	CHUNK_LENGTH,
	DATASET_DIR,
	INPUT_DIR,
	MEL_SILENCE,
	PREPROCESS_BATCH_SIZE,
	AUDIO_LOAD_WORKERS,
)
from src.audio_utils import SpeakerEmbeddingExtractor, get_logmelspec_from_waveform, load_audio_waveform, release_gpu_memory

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

IC0A_SUFFIX = "_IC0A.wav"
IC0B_SUFFIX = "_IC0B.wav"


def _conversation_id(audio_file: Path) -> str:
	return "_".join(audio_file.stem.split("_")[:-1])


def _chunk_paths(output_dir: Path, convo_id: str, start_sec: int) -> tuple[Path, Path]:
	return (
		output_dir / f"{convo_id}_{start_sec}_mel.pt",
		output_dir / f"{convo_id}_{start_sec}_embeddings.pt",
	)


def _legacy_paths(output_dir: Path, convo_id: str) -> tuple[Path, Path]:
	return (
		output_dir / f"{convo_id}_mel.pt",
		output_dir / f"{convo_id}_embeddings.pt",
	)


def _num_chunks(total_frames: int) -> int:
	return (total_frames + CHUNK_FRAMES - 1) // CHUNK_FRAMES


def _slice_and_save_chunks(
	convo_id: str,
	mel: torch.Tensor,
	embeddings: torch.Tensor,
	output_dir: Path,
) -> None:
	"""mel (128, T), embeddings (T, D) を CHUNK_FRAMES ずつ保存する。"""
	output_dir.mkdir(parents=True, exist_ok=True)
	total_frames = mel.shape[1]
	for i in range(_num_chunks(total_frames)):
		start_sec = i * CHUNK_LENGTH
		start_frame = i * CHUNK_FRAMES
		end_frame = start_frame + CHUNK_FRAMES

		if end_frame > mel.shape[1]:
			pad = end_frame - mel.shape[1]
			mel_chunk = torch.cat([mel[:, start_frame:], MEL_SILENCE.expand(-1, pad)], dim=1)
		else:
			mel_chunk = mel[:, start_frame:end_frame]

		if end_frame > embeddings.shape[0]:
			pad = end_frame - embeddings.shape[0]
			emb_chunk = torch.cat(
				[embeddings[start_frame:, :], embeddings[-1:].expand(pad, -1)],
				dim=0,
			)
		else:
			emb_chunk = embeddings[start_frame:end_frame, :]

		mel_path, emb_path = _chunk_paths(output_dir, convo_id, start_sec)
		torch.save(mel_chunk.cpu(), mel_path)
		torch.save(emb_chunk.cpu(), emb_path)


def _iter_target_audio_files() -> Generator[Path, None, None]:
	for speaker_dir in sorted(Path(DATASET_DIR).glob("*")):
		if not speaker_dir.is_dir():
			continue
		for conversation_dir in sorted(speaker_dir.glob("*")):
			if not conversation_dir.is_dir():
				continue
			for audio_file in sorted(conversation_dir.glob("*.wav")):
				name = audio_file.name
				if name.endswith(IC0A_SUFFIX) or name.endswith(IC0B_SUFFIX):
					yield audio_file


def _load_audio_batch(paths: list[str], workers: int) -> list[np.ndarray]:
	if len(paths) == 1:
		return [load_audio_waveform(paths[0])]
	with ThreadPoolExecutor(max_workers=min(workers, len(paths))) as executor:
		return list(executor.map(load_audio_waveform, paths))


def _process_one(
	audio_file: Path,
	audio: np.ndarray,
	extractor: SpeakerEmbeddingExtractor,
	output_dir: Path,
) -> None:
	convo_id = _conversation_id(audio_file)

	mel = get_logmelspec_from_waveform(audio)
	embeddings = extractor.from_waveform(audio)
	_slice_and_save_chunks(convo_id, mel.cpu(), embeddings.cpu(), output_dir)
	del mel, embeddings


def _is_chunk_mel_file(path: Path) -> bool:
	return re.match(r"^.+_\d+_mel\.pt$", path.name) is not None


def _slice_legacy_one(convo_id: str, output_dir: Path, remove_legacy: bool) -> None:
	legacy_mel_path, legacy_emb_path = _legacy_paths(output_dir, convo_id)
	if not legacy_mel_path.exists() or not legacy_emb_path.exists():
		return
	mel = torch.load(legacy_mel_path, map_location="cpu")
	embeddings = torch.load(legacy_emb_path, map_location="cpu")
	_slice_and_save_chunks(convo_id, mel, embeddings, output_dir)
	if remove_legacy:
		legacy_mel_path.unlink()
		legacy_emb_path.unlink()


def slice_legacy_tensors(
	input_dir: str | Path = INPUT_DIR,
	remove_legacy: bool = True,
) -> None:
	"""会話単位の {id}_mel.pt / {id}_embeddings.pt をチャンクファイルに変換する。"""
	input_dir = Path(input_dir)
	for mel_path in sorted(input_dir.glob("*_mel.pt")):
		if _is_chunk_mel_file(mel_path):
			continue
		convo_id = mel_path.stem.removesuffix("_mel")
		_slice_legacy_one(convo_id, input_dir, remove_legacy)


def slice_legacy_tensors_in_splits(
	cejc_dir: str | Path = INPUT_DIR,
	remove_legacy: bool = True,
) -> None:
	"""train / valid / test 各ディレクトリ内の legacy テンソルをチャンク化する。"""
	cejc_dir = Path(cejc_dir)
	for split_dir in ("train", "valid", "test"):
		split_path = cejc_dir / split_dir
		if split_path.is_dir():
			slice_legacy_tensors(split_path, remove_legacy=remove_legacy)


def preprocess_audio(
	batch_size: int = PREPROCESS_BATCH_SIZE,
	skip_existing: bool = True,
	load_workers: int = AUDIO_LOAD_WORKERS,
	output_dir: str | Path = INPUT_DIR,
) -> None:
	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	audio_files = list(_iter_target_audio_files())
	extractor = SpeakerEmbeddingExtractor()

	try:
		for batch_start in range(0, len(audio_files), batch_size):
			batch = audio_files[batch_start : batch_start + batch_size]

			to_process: list[Path] = []
			for audio_file in batch:
				convo_id = _conversation_id(audio_file)
				if skip_existing:
					first_mel, first_emb = _chunk_paths(output_dir, convo_id, 0)
					if first_mel.exists() and first_emb.exists():
						continue
					legacy_mel, legacy_emb = _legacy_paths(output_dir, convo_id)
					if legacy_mel.exists() and legacy_emb.exists():
						_slice_legacy_one(convo_id, output_dir, remove_legacy=True)
						continue
				to_process.append(audio_file)

			if not to_process:
				continue

			paths = [str(f) for f in to_process]
			waveforms = _load_audio_batch(paths, load_workers)
			for audio_file, audio in zip(to_process, waveforms, strict=True):
				_process_one(audio_file, audio, extractor, output_dir)
				del audio

			release_gpu_memory()
	finally:
		del extractor
		release_gpu_memory()

def copy_csv_files() -> None:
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
	# copy_csv_files()
	# copy_csv_files_from_split()
	# preprocess_audio(skip_existing=True)
	# normalize_csv_files()
	fillna_csv_files()
