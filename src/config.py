import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_DIR = "/db/CEJC/data"
INPUT_DIR = "./data/input"
OUTPUT_DIR = "./data/output"

# 話者埋め込みのウィンドウ幅とホップサイズ
WINDOW_SIZE = 0.5
HOP_SIZE = 0.01

# 使用するWhisperの事前学習済みモデル
MODEL_NAME = "large-v3"