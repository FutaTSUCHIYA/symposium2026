import gc
from typing import Union
import numpy as np
import torch
import whisper
from pyannote.audio import Model, Inference
import soundfile as sf

from src.config import DEVICE, WINDOW_SIZE, HOP_SIZE, OFFSET, N_MELS, EMBEDDING_INFERENCE_BATCH_SIZE


@torch.inference_mode()
def get_logmelspec_from_waveform(audio: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
	return whisper.log_mel_spectrogram(audio, n_mels=N_MELS, device=DEVICE)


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
	def from_waveform(self, audio: np.ndarray, sr: int) -> torch.Tensor:
		waveform = torch.from_numpy(audio).unsqueeze(0)
		waveform, sample_rate = self.inference.model.audio({"waveform": waveform, "sample_rate": sr})
		output = self.inference.slide(waveform, sample_rate, hook=None)
		embeddings = torch.from_numpy(output.data)
		# embeddingsとmelのフレーム数を合わせるためにパディングを行う
		embeddings = torch.cat([embeddings[:1].expand(OFFSET, -1), embeddings, embeddings[-1:].expand(OFFSET - 1, -1)], dim=0)
		return embeddings


if __name__ == "__main__":
	audio_path = "./data/input/denonbu50_16k.wav"
	extractor = SpeakerEmbeddingExtractor()
	try:
		audio = sf.read(audio_path)
		embeddings = extractor.from_waveform(audio)
		torch.save(embeddings, "./data/input/denonbu50_16k_embeddings.pt")
		del embeddings

		mel = get_logmelspec_from_waveform(audio)
		torch.save(mel.cpu(), "./data/input/denonbu50_16k_mel.pt")
		del mel, audio
	finally:
		del extractor
		release_gpu_memory()
