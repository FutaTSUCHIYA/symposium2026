import gc
from concurrent.futures import ThreadPoolExecutor
from typing import Union
import numpy as np
import torch
import whisper
from pyannote.audio import Model, Inference
from whisper.audio import SAMPLE_RATE

from config import (
	DEVICE,
	WINDOW_SIZE,
	HOP_SIZE,
	OFFSET,
	N_MELS,
	EMBEDDING_INFERENCE_BATCH_SIZE,
)


def load_audio_waveform(audio_path: str) -> np.ndarray:
	return whisper.load_audio(audio_path)


@torch.inference_mode()
def get_logmelspec_from_waveform(audio: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
	return whisper.log_mel_spectrogram(audio, n_mels=N_MELS, device=DEVICE)


def get_logmelspec(audio_path: str) -> torch.Tensor:
	audio = load_audio_waveform(audio_path)
	mel = get_logmelspec_from_waveform(audio)
	del audio
	return mel


def release_gpu_memory() -> None:
	gc.collect()
	if torch.cuda.is_available():
		torch.cuda.empty_cache()


class SpeakerEmbeddingExtractor:
	"""話者埋め込みモデルを1回だけ読み込み、推論を再利用する。"""

	def __init__(self, inference_batch_size: int = EMBEDDING_INFERENCE_BATCH_SIZE):
		model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
		self.inference = Inference(
			model,
			window="sliding",
			duration=WINDOW_SIZE,
			step=HOP_SIZE,
			device=DEVICE,
			batch_size=inference_batch_size,
		)

	@torch.inference_mode()
	def from_waveform(self, audio: np.ndarray) -> torch.Tensor:
		waveform = torch.from_numpy(audio).unsqueeze(0)
		file = {"waveform": waveform, "sample_rate": SAMPLE_RATE}
		waveform, sample_rate = self.inference.model.audio(file)
		output = self.inference.slide(waveform, sample_rate, hook=None)
		embeddings = torch.from_numpy(output.data)
		# embeddingsとmelのフレーム数を合わせるためにパディングを行う
		embeddings = torch.cat([embeddings[:1].expand(OFFSET, -1), embeddings, embeddings[-1:].expand(OFFSET - 1, -1)], dim=0)
		return embeddings

	@torch.inference_mode()
	def __call__(self, audio_path: str) -> torch.Tensor:
		return self.from_waveform(load_audio_waveform(audio_path))


def get_speaker_embedding(
	audio_path: str,
	extractor: SpeakerEmbeddingExtractor | None = None,
) -> torch.Tensor:
	"""後方互換用。extractor未指定時は都度モデルを読み込む（非推奨）。"""
	if extractor is None:
		extractor = SpeakerEmbeddingExtractor()
	return extractor(audio_path).to(DEVICE)


if __name__ == "__main__":
	audio_path = "./data/input/denonbu50_16k.wav"
	extractor = SpeakerEmbeddingExtractor()
	try:
		audio = load_audio_waveform(audio_path)
		embeddings = extractor.from_waveform(audio)
		torch.save(embeddings, "./data/input/denonbu50_16k_embeddings.pt")
		del embeddings

		mel = get_logmelspec_from_waveform(audio)
		torch.save(mel.cpu(), "./data/input/denonbu50_16k_mel.pt")
		del mel, audio
	finally:
		del extractor
		release_gpu_memory()
