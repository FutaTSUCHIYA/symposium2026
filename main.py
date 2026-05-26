import torch
import whisper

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

if __name__ == "__main__":
    train(type="B")
