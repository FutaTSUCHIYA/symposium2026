import torch
import os
import sys

from src.config import DEVICE, INPUT_DIR, OUTPUT_DIR, BATCH_SIZE, MAX_STEPS, VAL_EVERY, GREEDY_EVERY, LOG_EVERY, PATIENCE, SAVE_EVERY, NUM_WORKERS, TRAINABLE_BY_TYPE, N_TEXT_CTX, VAL_MAX_BATCHES, DECODE_MAX_BATCHES
from src.dataset import get_dataloaders
from src.model import WhisperSETypeA, WhisperSETypeB, WhisperSETypeC, configure_adapter_training, load_trainable_checkpoint
from src.trainer import train_loop

"""
学習ステージ
STAGE1: 追加したモジュールのパラメータのみtrainable
STAGE2: 追加したモジュールのパラメータ + Whisper Decoderの後段がtrainable
"""

def train(type: str, model_path: str | None = None):
    """
    type: モデルの種類 (A, B, C)
    model_path: モデルのパス; 学習STAGEのFlagを兼ねる
    """
    train_loader = get_dataloaders(f"{INPUT_DIR}/train", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    # val_loader は val_max_batches で短縮
    val_loader = get_dataloaders(f"{INPUT_DIR}/valid", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, val_max_batches=VAL_MAX_BATCHES)
    # val_subset_loader は decode_max_batches で短縮
    # DECODE_MAX_BATCHES を VAL_MAX_BATCHES の 約数で定義すると、val_subset_loader は val_loader の subset になる
    val_subset_loader = get_dataloaders(f"{INPUT_DIR}/valid", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, val_max_batches=DECODE_MAX_BATCHES)

    if type == "A":
        model = WhisperSETypeA().to(DEVICE)
    elif type == "B":
        model = WhisperSETypeB().to(DEVICE)
    elif type == "C":
        model = WhisperSETypeC().to(DEVICE)
    else:
        raise ValueError(f"Only 'A', 'B', or 'C' are allowed for type")
    
    if model_path is not None:
        missing, unexpected = load_trainable_checkpoint(model, model_path, DEVICE)
        print(f"Model loaded from {model_path} (missing={len(missing)}, unexpected={len(unexpected)})")
        # 追加モジュールの学習済み->Decoderも学習可能にする
        configure_adapter_training(model, TRAINABLE_BY_TYPE[type] + TRAINABLE_BY_TYPE["STAGE2"])
    else:
        configure_adapter_training(model, TRAINABLE_BY_TYPE[type])
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(trainable)

    optimizer = torch.optim.AdamW(trainable, lr=1e-5)
    # TypeBでlossの推移が激遅だったので、学習率を固定
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=1.0, total_iters=MAX_STEPS)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

    history, finish_time = train_loop(
        model, train_loader, val_loader,
        optimizer, scheduler, criterion, trainable,
        stage2=model_path is not None,
        device=DEVICE,
        max_steps=MAX_STEPS,
        log_every=LOG_EVERY,
        val_every=VAL_EVERY,
        greedy_every=GREEDY_EVERY,
        patience=PATIENCE,
        save_every=SAVE_EVERY,
        output_dir=OUTPUT_DIR,
        model_type=type,
        val_subset_loader=val_subset_loader,
        val_max_batches=VAL_MAX_BATCHES,
        decode_max_batches=DECODE_MAX_BATCHES,
    )   # val_max_batches=VAL_MAX_BATCHES は val_loader の引数で実施済み
    return history, finish_time

def token_length_distribution():
    """
    正解ラベルがN_TEXT_CTXより長いバッチを検出する
    """
    from torch.utils.data import DataLoader
    from src.dataset import CEJCDataset, collate_fn
    import json
    train_loader = DataLoader(CEJCDataset(f"{INPUT_DIR}/train"), batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = get_dataloaders(f"{INPUT_DIR}/valid", batch_size=1, num_workers=NUM_WORKERS)
    test_loader = get_dataloaders(f"{INPUT_DIR}/test", batch_size=1, num_workers=NUM_WORKERS)

    longer_label_list = list(dict())
    print("Train:")
    for batch_idx, (_, _, labels_batch) in enumerate(train_loader):
        if labels_batch.shape[1] > N_TEXT_CTX:
            print(batch_idx, labels_batch.shape[1], "too long")
            longer_label_list.append({"split": "train", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})
        elif labels_batch.shape[1] > N_TEXT_CTX - 50:
            print(batch_idx, labels_batch.shape[1], "cautious")
            longer_label_list.append({"split": "train", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})

    print("Valid:")
    for batch_idx, (_, _, labels_batch) in enumerate(val_loader):
        if labels_batch.shape[1] > N_TEXT_CTX:
            print(batch_idx, labels_batch.shape[1], "too long")
            longer_label_list.append({"split": "valid", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})
        elif labels_batch.shape[1] > N_TEXT_CTX - 50:
            print(batch_idx, labels_batch.shape[1], "cautious")
            longer_label_list.append({"split": "valid", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})

    print("Test:")
    for batch_idx, (_, _, labels_batch) in enumerate(test_loader):
        if labels_batch.shape[1] > N_TEXT_CTX:
            print(batch_idx, labels_batch.shape[1], "too long")
            longer_label_list.append({"split": "test", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})
        elif labels_batch.shape[1] > N_TEXT_CTX - 100:
            print(batch_idx, labels_batch.shape[1], "cautious")
            longer_label_list.append({"split": "test", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})

    with open(f"{INPUT_DIR}/longer_label_list.json", "w") as f:
        json.dump(longer_label_list, f, indent=4)


if __name__ == "__main__":
    type = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else None
    train(type=type, model_path=model_path)
