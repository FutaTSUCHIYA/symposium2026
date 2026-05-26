import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import Generator
from pathlib import Path
import numpy as np
import torch

from config import (
	DATASET_DIR,
	INPUT_DIR,
	PREPROCESS_BATCH_SIZE,
	AUDIO_LOAD_WORKERS,
)
from audio_utils import (
	SpeakerEmbeddingExtractor,
	get_logmelspec_from_waveform,
	load_audio_waveform,
	release_gpu_memory,
)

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


def _output_paths(audio_file: Path) -> tuple[str, str]:
	convo_id = _conversation_id(audio_file)
	return (
		os.path.join(INPUT_DIR, f"{convo_id}_mel.pt"),
		os.path.join(INPUT_DIR, f"{convo_id}_embeddings.pt"),
	)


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
) -> None:
	mel_path, emb_path = _output_paths(audio_file)

	mel = get_logmelspec_from_waveform(audio)
	embeddings = extractor.from_waveform(audio)

	torch.save(mel.cpu(), mel_path)
	torch.save(embeddings.cpu(), emb_path)
	del mel, embeddings


def preprocess_audio(
	batch_size: int = PREPROCESS_BATCH_SIZE,
	skip_existing: bool = True,
	load_workers: int = AUDIO_LOAD_WORKERS,
) -> None:
	os.makedirs(INPUT_DIR, exist_ok=True)
	audio_files = list(_iter_target_audio_files())
	extractor = SpeakerEmbeddingExtractor()

	try:
		for batch_start in range(0, len(audio_files), batch_size):
			batch = audio_files[batch_start : batch_start + batch_size]

			to_process: list[Path] = []
			for audio_file in batch:
				if skip_existing:
					mel_path, emb_path = _output_paths(audio_file)
					if os.path.exists(mel_path) and os.path.exists(emb_path):
						continue
				to_process.append(audio_file)

			if not to_process:
				continue

			paths = [str(f) for f in to_process]
			waveforms = _load_audio_batch(paths, load_workers)
			for audio_file, audio in zip(to_process, waveforms, strict=True):
				_process_one(audio_file, audio, extractor)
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
					convo_id = csv_file.stem.split("-")[0]
					shutil.copy(csv_file, os.path.join(INPUT_DIR, f"{convo_id}-luu.csv"))
				elif csv_file.name.endswith("-transUnit.csv"):
					convo_id = csv_file.stem.split("-")[0]
					shutil.copy(csv_file, os.path.join(INPUT_DIR, f"{convo_id}-transUnit.csv"))


if __name__ == "__main__":
    # copy_csv_files()
    preprocess_audio(skip_existing=False)
