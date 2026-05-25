import torch
from pyannote.audio import Model, Inference
import whisper

from config import DEVICE, WINDOW_SIZE, HOP_SIZE, N_MELS

def get_logmelspec(audio_path: str) -> torch.Tensor:
    audio = whisper.load_audio(audio_path)
    mel = whisper.log_mel_spectrogram(audio, n_mels=N_MELS).to(DEVICE)
    return mel

def get_speaker_embedding(audio_path: str) -> torch.Tensor:
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inference = Inference(model, window="sliding", duration=WINDOW_SIZE, step=HOP_SIZE).to(DEVICE)
    embeddings = inference(audio_path)
    return torch.from_numpy(embeddings.data).to(DEVICE)

if __name__ == "__main__":
    audio_path = "./data/input/denonbu50_16k.wav"
    embeddings = get_speaker_embedding(audio_path)
    torch.save(embeddings.data, "./data/input/denonbu50_16k_embeddings.pt")
    
    mel = get_logmelspec(audio_path)
    torch.save(mel, "./data/input/denonbu50_16k_mel.pt")