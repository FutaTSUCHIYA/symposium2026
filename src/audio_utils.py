import torch
from pyannote.audio import Model, Inference
import whisper

from config import DEVICE, WINDOW_SIZE, HOP_SIZE

def get_speaker_embedding(audio_path):
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inference = Inference(model, window="sliding", duration=WINDOW_SIZE, step=HOP_SIZE).to(DEVICE)
    embeddings = inference(audio_path)
    return embeddings

if __name__ == "__main__":
    audio_path = "./data/input/denonbu50_16k.wav"
    embeddings = get_speaker_embedding(audio_path)
    torch.save(embeddings.data, "./data/input/denonbu50_16k_embeddings.pt")
    
    audio = whisper.load_audio(audio_path)
    mel = whisper.log_mel_spectrogram(audio, n_mels=128).to(DEVICE)
    torch.save(mel, "./data/input/denonbu50_16k_mel.pt")