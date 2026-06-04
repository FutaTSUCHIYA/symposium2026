import torch
import sys

from src.config import DEVICE, INPUT_DIR, OUTPUT_DIR, BATCH_SIZE, MAX_STEPS, VAL_EVERY, LOG_EVERY, PATIENCE_STEPS, SAVE_EVERY, NUM_WORKERS, TRAINABLE_BY_TYPE, N_TEXT_CTX
from src.dataset import get_dataloaders
from src.model import WhisperSETypeA, WhisperSETypeB, WhisperSETypeC, configure_adapter_training
from src.trainer import train_loop

def train(type: str):    
    train_loader = get_dataloaders(f"{INPUT_DIR}/train", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    val_loader = get_dataloaders(f"{INPUT_DIR}/valid", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

    if type == "A":
        model = WhisperSETypeA().to(DEVICE)
    elif type == "B":
        model = WhisperSETypeB().to(DEVICE)
    elif type == "C":
        model = WhisperSETypeC().to(DEVICE)
    else:
        raise ValueError(f"Only 'A', 'B', or 'C' are allowed for type")
    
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
        max_steps=MAX_STEPS,
        val_every=VAL_EVERY,
        log_every=LOG_EVERY,
        patience_steps=PATIENCE_STEPS,
        output_dir=OUTPUT_DIR,
        model_type=type,
        device=DEVICE,
        val_max_batches=200,   # 任意: val を短縮（全 valid は重い）
    )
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
        elif labels_batch.shape[1] > N_TEXT_CTX - 50:
            print(batch_idx, labels_batch.shape[1], "cautious")
            longer_label_list.append({"split": "test", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})

    with open(f"{INPUT_DIR}/longer_label_list.json", "w") as f:
        json.dump(longer_label_list, f, indent=4)


if __name__ == "__main__":
    type = sys.argv[1]
    train(type=type)
