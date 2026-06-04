import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_DIR = "/db/CEJC/data"
INPUT_DIR = "./data/input/CEJC"
OUTPUT_DIR = "./data/output/CEJC"

# 使用するラベルファイルの種類（"luu" or "transUnit"）
CSV_TYPE = "transUnit"

SAMPLE_RATE = 16000

# 前処理: pyannote内部チャンクのバッチサイズ
EMBEDDING_INFERENCE_BATCH_SIZE = 4096
# 話者埋め込みのウィンドウ幅とホップサイズ
WINDOW_SIZE = 0.5
HOP_SIZE = 0.01
# 話者埋め込みにパディングするフレーム数（前:OFFSET, 後:OFFSET-1）
OFFSET = int(WINDOW_SIZE / HOP_SIZE / 2)

# 使用するWhisperの事前学習済みモデル
MODEL_NAME = "large-v3"
N_MELS = 128
# Whisperの入力長（秒）
CHUNK_LENGTH = 30
# Whisperのフレームレート（1秒あたりのフレーム数）
FRAMES_PER_SECOND = 100
# 1チャンクのフレーム数（CHUNK_LENGTH 秒分）
CHUNK_FRAMES = CHUNK_LENGTH * FRAMES_PER_SECOND
# デコーダーの最大入力長
N_TEXT_CTX = 448

# モデル学習時のバッチサイズ
BATCH_SIZE = 2
# step 基準の学習設定
MAX_STEPS = 20000          		# 学習を終了するstep数
LOG_EVERY = 100             	# 何 step ごとに train loss を記録
VAL_EVERY = LOG_EVERY * 2		# 何 step ごとに validation を行う
GREEDY_EVERY = VAL_EVERY * 5	# 何 step ごとに greedy decode を行う
PATIENCE = 5  					# val または greedy decode の改善なしで止める回数
SAVE_EVERY = None           	# 任意: 5000 step ごとに checkpoint
VAL_MAX_BATCHES = 200       	# validationの最大バッチ数
DECODE_MAX_BATCHES = VAL_MAX_BATCHES // 10    # greedy decodeの最大バッチ数
# データローダーのワーカー数
NUM_WORKERS = 2
# STAGE2における学習可能なデコーダーブロックの数
N_DECODER_BLOCKS = 2
N_TEXT_LAYERS = 32  # large-v3
STAGE2_DECODER_BLOCKS = [
    f"pretrained_model.decoder.blocks.{i}"
    for i in range(N_TEXT_LAYERS - N_DECODER_BLOCKS, N_TEXT_LAYERS)
]
# → blocks.30, blocks.31
# 各モデルの学習可能モジュール
TRAINABLE_BY_TYPE = {
	"A": ["pretrained_model.encoder.conv1"],
	"B": ["linear"],
	"C": ["downsample", "linear"],
	"STAGE2": STAGE2_DECODER_BLOCKS + ["pretrained_model.decoder.ln"],
}
# タイムスタンプトークンと話者トークンの使用
WITH_TIMESTAMP_TOKENS = False
WITH_SPEAKER_TOKENS = False

# プロンプトとEOTを除いたテキストの最小トークン数
MIN_TEXT_TOKENS_LENGTH = 2
# デコード時の同一トークンの連続回数の最大値
MAX_REPEATS = 5