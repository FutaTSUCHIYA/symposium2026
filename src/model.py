import torch
import torch.nn as nn
import whisper
from pyannote.audio import Model
from pathlib import Path

from src.config import MODEL_NAME, DEVICE

class WhisperSETypeA(nn.Module):
    """
    Whisper Encoderの入力に256次元Speaker Embeddingを次元方向にconcatしたモデル
    """
    def __init__(self, model_name=MODEL_NAME, device=DEVICE):
        super().__init__()
        self.pretrained_model = whisper.load_model(model_name, device=device)
        
        old_conv1 = self.pretrained_model.encoder.conv1
        # n_mels+256次元の入力を受け取る新しいconv1d layerを定義
        new_conv1 = nn.Conv1d(
            in_channels=self.pretrained_model.dims.n_mels + 256,
            out_channels=old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding
        )
        with torch.no_grad():
            # new_conv1の重みを定義、old_conv1の重みで初期化(元々のn_mels次元分)
            new_weight = new_conv1.weight.clone()
            new_weight[:, :self.pretrained_model.dims.n_mels, :] = old_conv1.weight
            # 残りの256次元分の重みを0.01 * 平均値で初期化
            mean_w = old_conv1.weight.mean(dim=(1, 2), keepdim=True)
            new_weight[:, self.pretrained_model.dims.n_mels:, :] = 0.01 * mean_w.expand(-1, 256, -1)
            # .copy_()を使用して安全に重み&バイアスを更新
            new_conv1.weight.copy_(new_weight)
            new_conv1.bias.copy_(old_conv1.bias)
        self.pretrained_model.encoder.conv1 = new_conv1

    def forward(self, mel, speaker_embedding, tokens):
        xa = self.encode(mel, speaker_embedding)
        return self.decode(tokens, xa)

    def encode(self, mel, speaker_embedding):
        features = torch.cat([mel, speaker_embedding.transpose(1, 2)], dim=1)
        return self.pretrained_model.encoder(features)

    def decode(self, tokens, xa, kv_cache=None):
        return self.pretrained_model.decoder(tokens, xa, kv_cache=kv_cache)

class WhisperSETypeB(nn.Module):
    """
    256次元Speaker Embeddingを線形層で128次元に変換し、Whisper Encoderの入力に加算するモデル
    """
    def __init__(self, model_name=MODEL_NAME, device=DEVICE):
        super().__init__()
        self.pretrained_model = whisper.load_model(model_name, device=device)
        self.linear = nn.Linear(256, 128, device=device)

    def forward(self, mel, speaker_embedding, tokens):
        xa = self.encode(mel, speaker_embedding)
        return self.decode(tokens, xa)

    def encode(self, mel, speaker_embedding):
        speaker_features = self.linear(speaker_embedding)
        return self.pretrained_model.encoder(mel + speaker_features.transpose(1, 2))

    def decode(self, tokens, xa, kv_cache=None):
        return self.pretrained_model.decoder(tokens, xa, kv_cache=kv_cache)

class WhisperSETypeC(nn.Module):
    """
    256次元Speaker Embeddingを線形層で1280次元に変換し、Whisper Encoderの出力に加算するモデル
    Whisper Encoderの出力はconv2のstride=2で時間方向にダウンサンプリングされているため、Speaker Embeddingを加算する際にも同様にダウンサンプリングする必要がある
    """
    def __init__(self, model_name=MODEL_NAME, device=DEVICE):
        super().__init__()
        self.pretrained_model = whisper.load_model(model_name, device=device)
        self.downsample = nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1)
        self.linear = nn.Linear(256, 1280, device=device)

    def forward(self, mel, speaker_embedding, tokens):
        xa = self.encode(mel)
        embedding_downsampled = self.downsample(speaker_embedding.transpose(1, 2))
        speaker_features = self.linear(embedding_downsampled.transpose(1, 2))
        return self.decode(tokens, xa, speaker_features)

    def encode(self, mel):
        return self.pretrained_model.encoder(mel)

    def decode(self, tokens, xa, speaker_features, kv_cache=None):
        """speaker_featuresはEncoder出力に形状をそろえたものを想定"""
        return self.pretrained_model.decoder(tokens, xa + speaker_features, kv_cache=kv_cache)


def set_requires_grad(module: nn.Module, flag: bool) -> None:
	for p in module.parameters():
		p.requires_grad = flag

def freeze_all(model: nn.Module) -> None:
	set_requires_grad(model, False)

def unfreeze_modules(model: nn.Module, names: list[str]) -> None:
	for name in names:
		set_requires_grad(model.get_submodule(name), True)

def configure_adapter_training(model: nn.Module, trainable_names: list[str]) -> None:
	"""全体を止めてから、指定サブモジュールだけ学習可能にする。"""
	freeze_all(model)
	unfreeze_modules(model, trainable_names)

def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
	return {
		name: param.detach().cpu().clone()
		for name, param in model.named_parameters()
		if param.requires_grad
	}

def save_trainable_checkpoint(model: nn.Module, path: str | Path) -> int:
	state = trainable_state_dict(model)
	Path(path).parent.mkdir(parents=True, exist_ok=True)
	torch.save(state, path)
	return len(state)

def load_trainable_checkpoint(
	model: nn.Module,
	path: str | Path,
	device=DEVICE,
) -> tuple[list[str], list[str]]:
	state = torch.load(path, map_location=device, weights_only=False)
	return model.load_state_dict(state, strict=False)