import torch

MODEL_NAME = "large-v3"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")