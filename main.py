import torch

from src.config import DEVICE, INPUT_DIR, OUTPUT_DIR, BATCH_SIZE, EPOCHS, NUM_WORKERS, PATIENCE, TRAINABLE_BY_TYPE
from src.dataset import get_dataloaders
from src.model import WhisperSETypeA, WhisperSETypeB, WhisperSETypeC, configure_adapter_training
from src.trainer import train_epoch, val_epoch, loss_curve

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
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

    train_losses = []
    val_losses = []
    best_loss = float('inf')
    patience_counter = 0
    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, trainable, DEVICE)
        val_loss = val_epoch(model, val_loader, criterion, DEVICE)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), f"{OUTPUT_DIR}/models/{type}_best.pth")
            print(f"Best loss updated: {best_loss:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch} with patience {patience_counter}")
                break

    loss_curve(train_losses, val_losses, type, OUTPUT_DIR)
    return

def token_length_distribution():
    from torch.utils.data import DataLoader
    from src.dataset import CEJCDataset, collate_fn
    import json
    train_loader = DataLoader(CEJCDataset(f"{INPUT_DIR}/train"), batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = get_dataloaders(f"{INPUT_DIR}/valid", batch_size=1, num_workers=NUM_WORKERS)
    test_loader = get_dataloaders(f"{INPUT_DIR}/test", batch_size=1, num_workers=NUM_WORKERS)

    longer_label_list = list(dict())
    print("Train:")
    for batch_idx, (_, _, labels_batch) in enumerate(train_loader):
        if labels_batch.shape[1] > 448:
            print(batch_idx, labels_batch.shape[1], "too long")
            longer_label_list.append({"split": "train", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})
        elif labels_batch.shape[1] >400:
            print(batch_idx, labels_batch.shape[1], "cautious")
            longer_label_list.append({"split": "train", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})

    print("Valid:")
    for batch_idx, (_, _, labels_batch) in enumerate(val_loader):
        if labels_batch.shape[1] > 448:
            print(batch_idx, labels_batch.shape[1], "too long")
            longer_label_list.append({"split": "valid", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})
        elif labels_batch.shape[1] >400:
            print(batch_idx, labels_batch.shape[1], "cautious")
            longer_label_list.append({"split": "valid", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})

    print("Test:")
    for batch_idx, (_, _, labels_batch) in enumerate(test_loader):
        if labels_batch.shape[1] > 448:
            print(batch_idx, labels_batch.shape[1], "too long")
            longer_label_list.append({"split": "test", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})
        elif labels_batch.shape[1] >400:
            print(batch_idx, labels_batch.shape[1], "cautious")
            longer_label_list.append({"split": "test", "batch_idx": batch_idx, "label_length": labels_batch.shape[1]})

    with open(f"{INPUT_DIR}/longer_label_list.json", "w") as f:
        json.dump(longer_label_list, f, indent=4)


if __name__ == "__main__":
    train(type="B")
