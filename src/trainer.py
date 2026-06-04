import os
import torch
from tqdm import tqdm
import json
from collections import deque
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from whisper.tokenizer import get_tokenizer
from src.config import DEVICE

def train_epoch(model, dataloader, optimizer, scheduler, criterion, trainable_parameters, device=DEVICE):
    model.train()
    total_loss = 0
    tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")

    # tqdmでプログレスバーを表示
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch_idx, (_, _, mel_chunks, embeddings_chunks, labels_batch) in enumerate(progress_bar):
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
        
        # with torch.autocast(device_type=str(device), dtype=torch.bfloat16):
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
    tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")
    progress_bar = tqdm(dataloader, desc="Validating")
    with torch.inference_mode():
        for batch_idx, (_, _, mel_chunks, embeddings_chunks, labels_batch) in enumerate(progress_bar):
            mel_chunks = mel_chunks.to(device)
            embeddings_chunks = embeddings_chunks.to(device)
            labels_batch = labels_batch.to(device)
        
            dec_input = labels_batch[:, :-1].clone()
            dec_input[dec_input == -100] = tokenizer.eot
            dec_target = labels_batch[:, 1:]
            
            outputs = model(mel_chunks, embeddings_chunks, dec_input)
            loss = criterion(outputs.reshape(-1, outputs.size(-1)), dec_target.reshape(-1))
            total_loss += loss.item()        
            progress_bar.set_postfix({"Val Loss": loss.item()})

    return total_loss / len(dataloader)

def plot_loss_epoch(train_losses, val_losses, type, output_dir):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", alpha=0.8)
    plt.plot(val_losses, label="Val Loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve: Model Type {type}")
    plt.legend()
    plt.savefig(f"{output_dir}/figures/{type}_loss_curve_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")


def train_one_step(model, batch, optimizer, scheduler, criterion, trainable_parameters, tokenizer, device=DEVICE):
    _, _, mel, emb, labels = batch
    mel = mel.to(device, non_blocking=True)
    emb = emb.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    dec_input = labels[:, :-1].clone()
    dec_input[dec_input == -100] = tokenizer.eot
    dec_target = labels[:, 1:]

    optimizer.zero_grad(set_to_none=True)
    outputs = model(mel, emb, dec_input)
    loss = criterion(
        outputs.reshape(-1, outputs.size(-1)),
        dec_target.reshape(-1),
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
    optimizer.step()
    scheduler.step()

    return loss.item()

@torch.inference_mode()
def validate(model, dataloader, criterion, tokenizer, device=DEVICE, max_batches=None):
    model.eval()
    total_loss = 0.0
    n = 0
    for batch in dataloader:
        _, _, mel, emb, labels = batch
        mel = mel.to(device, non_blocking=True)
        emb = emb.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        dec_input = labels[:, :-1].clone()
        dec_input[dec_input == -100] = tokenizer.eot
        dec_target = labels[:, 1:]

        outputs = model(mel, emb, dec_input)
        loss = criterion(
            outputs.reshape(-1, outputs.size(-1)),
            dec_target.reshape(-1),
        )
        total_loss += loss.item()
        n += 1
        if max_batches is not None and n >= max_batches:
            break
    model.train()
    return total_loss / max(n, 1)

def train_loop(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    criterion,
    trainable_parameters,
    *,
    max_steps: int,
    val_every: int,
    log_every: int,
    patience_steps: int,
    save_every: int | None = None,
    output_dir: str,
    model_type: str,
    device=DEVICE,
    val_max_batches=None,   # val を短縮したいとき（例: 200 batch だけ）
):
    tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")
    model.train()

    # loss 記録
    history = {
        "train_step": [],      # 記録した step
        "train_loss": [],      # その時点の移動平均 loss
        "val_step": [],        # val を実行した step
        "val_loss": [],
    }
    recent_losses = deque(maxlen=50)   # 移動平均用

    global_step = 0
    best_val = float("inf")
    last_improve_step = 0
    steps_per_epoch = len(train_loader)
    train_iter = iter(train_loader)
    pbar = tqdm(total=max_steps, desc="Training", unit="step")

    while global_step < max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)   # epoch 境界をまたいで続行
            batch = next(train_iter)

        loss = train_one_step(
            model, batch, optimizer, scheduler, criterion,
            trainable_parameters, tokenizer, device,
        )
        global_step += 1
        recent_losses.append(loss)
        pbar.update(1)
        epoch = global_step / steps_per_epoch
        pbar.set_postfix({"loss": loss, "avg50": sum(recent_losses) / len(recent_losses), "epoch": f"{epoch:.2f}"})

        # train loss 記録（生値ではなく移動平均推奨）
        if global_step % log_every == 0:
            avg_loss = sum(recent_losses) / len(recent_losses)
            history["train_step"].append(global_step)
            history["train_loss"].append(avg_loss)
            print(f"[step {global_step}] train_loss(avg50)={avg_loss:.4f}")

        # validation
        if global_step % val_every == 0:
            val_loss = validate(
                model, val_loader, criterion, tokenizer, device,
                max_batches=val_max_batches,
            )
            history["val_step"].append(global_step)
            history["val_loss"].append(val_loss)
            print(f"[step {global_step}] val_loss={val_loss:.4f}")

            if val_loss < best_val:
                best_val = val_loss
                last_improve_step = global_step
                ckpt = Path(output_dir) / "models" / f"{model_type}_best.pth"
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt)
                print(f"  -> best updated: {best_val:.4f}")

            if global_step - last_improve_step >= patience_steps:
                print(f"Early stop at step {global_step} (no val improve for {patience_steps} steps)")
                break
        
        if save_every is not None and global_step % save_every == 0:
            ckpt = Path(output_dir) / "models" / f"{model_type}_step{global_step}.pth"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt)
            print(f"Checkpoint saved at step {global_step}")

    pbar.close()

    finish_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.rename(Path(output_dir) / "models" / f"{model_type}_best.pth", Path(output_dir) / "models" / f"{model_type}_best_{finish_time}.pth")

    # JSON 保存 + グラフ
    fig_dir = Path(output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with open(fig_dir / f"{model_type}_loss_history_{finish_time}.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_loss_history(history, model_type, fig_dir, finish_time)

    return history, finish_time

def plot_loss_history(history, model_type, output_dir, finish_time):
    plt.figure(figsize=(10, 5))
    if history["train_step"]:
        plt.plot(history["train_step"], history["train_loss"], label="Train (avg50)", alpha=0.8)
    if history["val_step"]:
        plt.plot(history["val_step"], history["val_loss"], label="Val", marker="o")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve: Model Type {model_type}")
    plt.legend()
    plt.savefig(output_dir / f"{model_type}_loss_curve_{finish_time}.png")
    plt.close()