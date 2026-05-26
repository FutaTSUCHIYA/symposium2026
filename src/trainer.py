import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
from tqdm import tqdm
import matplotlib.pyplot as plt
from whisper.tokenizer import get_tokenizer

from src.config import DEVICE

def train_epoch(model, dataloader, optimizer, scheduler, criterion, trainable_parameters, device=DEVICE):
    model.train()
    total_loss = 0
    tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")

    # tqdmでプログレスバーを表示
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch_idx, (mel_chunks, embeddings_chunks, labels_batch) in enumerate(progress_bar):
        # データをGPU（または適切なデバイス）に送る
        mel_chunks = mel_chunks.to(device)                  # (Batch, N_MELS, 3000)
        embeddings_chunks = embeddings_chunks.to(device)    # (Batch, 3000, 256)
        labels_batch = labels_batch.to(device)              # (Batch, 揃えられたトークン長)
        
        # デコーダー入力と正解ラベルを1文字ずらす
        dec_input = labels_batch[:, :-1].clone()
        dec_input[dec_input == -100] = tokenizer.eot
        dec_target = labels_batch[:, 1:]
        
        # 勾配のリセット
        optimizer.zero_grad(set_to_none=True)
        
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            # 順伝播（Forward）
            outputs = model(mel_chunks, embeddings_chunks, dec_input) # 出力形状: (Batch, トークン長-1, 語彙数)
            # Lossの計算のために形状をフラットにする
            # CrossEntropyLossは (要素数, クラス数) の形を受け取るため
            loss = criterion(
                outputs.reshape(-1, outputs.size(-1)), 
                dec_target.reshape(-1)
            )
            # 逆伝播（Backward）
            loss.backward()
            # グラディエントクリッピング（勾配爆発を防ぐお守り）
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
            # パラメータの更新
            optimizer.step()

        scheduler.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({"Train Loss": loss.item()})
        
    return total_loss / len(dataloader)

def val_epoch(model, dataloader, criterion, device=DEVICE):
    model.eval()
    total_loss = 0
    
    progress_bar = tqdm(dataloader, desc="Validating")
    with torch.no_grad():
        for batch_idx, (mel_chunks, embeddings_chunks, labels_batch) in enumerate(progress_bar):
            mel_chunks = mel_chunks.to(device)
            embeddings_chunks = embeddings_chunks.to(device)
            labels_batch = labels_batch.to(device)
        
            dec_input = labels_batch[:, :-1]
            dec_target = labels_batch[:, 1:]
            
            outputs = model(mel_chunks, embeddings_chunks, dec_input)
            loss = criterion(outputs.reshape(-1, outputs.size(-1)), dec_target.reshape(-1))
            total_loss += loss.item()        
            progress_bar.set_postfix({"Val Loss": loss.item()})

    return total_loss / len(dataloader)

def loss_curve(train_losses, val_losses, type, output_dir):
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve: Model Type {type}")
    plt.legend()
    plt.savefig(f"{output_dir}/figures/{type}_loss_curve.png")