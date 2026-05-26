import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_DIR = "/db/CEJC/data"
INPUT_DIR = "./data/input/CEJC"
OUTPUT_DIR = "./data/output/CEJC"

# 使用するラベルファイルの種類（"luu" or "transUnit"）
CSV_TYPE = "transUnit"

# 話者埋め込みのウィンドウ幅とホップサイズ
WINDOW_SIZE = 0.5
HOP_SIZE = 0.01
# 話者埋め込みにパディングするフレーム数（前:OFFSET, 後:OFFSET-1）
OFFSET = int(WINDOW_SIZE / HOP_SIZE / 2)

# 前処理: ファイル単位のバッチサイズ / pyannote内部チャンクのバッチサイズ / 音声読み込み並列数
PREPROCESS_BATCH_SIZE = 16
EMBEDDING_INFERENCE_BATCH_SIZE = 64
AUDIO_LOAD_WORKERS = 8

# 使用するWhisperの事前学習済みモデル
MODEL_NAME = "large-v3"
N_MELS = 128
# Whisperの入力長（秒）
CHUNK_LENGTH = 30
# Whisperのフレームレート（1秒あたりのフレーム数）
FRAMES_PER_SECOND = 100
# 1チャンクのフレーム数（CHUNK_LENGTH 秒分）
CHUNK_FRAMES = CHUNK_LENGTH * FRAMES_PER_SECOND
# 無音フレームのmel
MEL_SILENCE = torch.FloatTensor(N_MELS,1).fill_(-1.5000)

# モデル学習時のバッチサイズとエポック数
BATCH_SIZE = 3
EPOCHS = 50
# データローダーのワーカー数
NUM_WORKERS = 8
# Early stoppingの閾値
PATIENCE = 5
# 各モデルの学習可能モジュール
TRAINABLE_BY_TYPE = {
	"A": ["pretrained_model.encoder.conv1"],
	"B": ["linear"],
	"C": ["downsample", "linear"],
}
# タイムスタンプトークンと話者トークンの使用
WITH_TIMESTAMP_TOKENS = False
WITH_SPEAKER_TOKENS = False