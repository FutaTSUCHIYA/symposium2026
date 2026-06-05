import os
import torch
from tqdm import tqdm
import json
from collections import deque
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from whisper.tokenizer import get_tokenizer
import jiwer

from src.config import DEVICE, DECODE_MAX_BATCHES, N_TEXT_CTX
from src.model import save_trainable_checkpoint
from src.inference import greedy_decode, tokens_to_text, decode_labels_row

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

@torch.inference_mode()
def validate_greedy(
    model,
    model_type: str,
    dataloader,
    tokenizer,
    device=DEVICE,
    max_batches: int = DECODE_MAX_BATCHES,
    max_gen_len: int = N_TEXT_CTX,
):
    """
    greedy decode を実行し、CERとJA比率を計算する
    Args:
        model: モデル
        model_type: モデルの種類 (A, B, C)
        dataloader: データローダー
        tokenizer: トークナイザー
        device: デバイス
        max_batches: 最大バッチ数（先頭からこの数だけ実行）
        max_gen_len: 最大生成長
    Returns:
        greedy_results: greedy decode 結果
            "greedy_cer": CER
            "ja_ratio": 日本語比率
            "empty_ratio": 空文字列比率
            "n_samples": サンプル数
    """
    model.eval()
    refs, hypos = [], []
    n_batches = 0
    for batch in dataloader:
        _, _, mel, emb, labels = batch
        mel = mel.to(device, non_blocking=True)
        emb = emb.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if model_type == "C":
            xa = model.encode(mel)
            emb_dec = model.downsample(emb.transpose(1, 2))
            emb_dec = model.linear(emb_dec.transpose(1, 2))
        else:
            xa = model.encode(mel, emb)
            emb_dec = emb  # greedy_decode では A/B は emb 未使用
        pred_ids = greedy_decode(
            model, model_type, xa, emb_dec, tokenizer, max_len=max_gen_len)
        for i in range(len(pred_ids)):
            hypos.append(tokens_to_text(pred_ids[i], tokenizer))
            refs.append(decode_labels_row(labels[i], tokenizer))
        n_batches += 1
        if n_batches >= max_batches:
            break
    model.train()  # train_loop に戻す
    cer = jiwer.cer(refs, hypos)
    ja_ratio = sum(
        any("\u3040" <= c <= "\u9fff" for c in h) for h in hypos
    ) / max(len(hypos), 1)
    empty_ratio = sum(not h.strip() for h in hypos) / max(len(hypos), 1)
    return {
        "greedy_cer": cer,
        "ja_ratio": ja_ratio,
        "empty_ratio": empty_ratio,
        "n_samples": len(hypos),
    }

def train_loop(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    criterion,
    trainable_parameters,
    *,
    stage2: bool = False,
    device=DEVICE,
    max_steps: int,
    log_every: int,
    val_every: int,
    greedy_every: int,
    patience: int,
    save_every: int | None = None,
    output_dir: str,
    model_type: str,
    val_subset_loader=None,
    val_max_batches=None,   # val を短縮したいとき（例: 200 batch だけ）
    decode_max_batches=None,   # decode を短縮したいとき（例: 20 batch だけ）
):
    """
    patience: val または greedy decode の改善なしで止める回数
    """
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
    if stage2:
        pth_prefix = f"{model_type}_STAGE2_"
    else:
        pth_prefix = f"{model_type}_"

    global_step = 0
    best_val = float("inf")
    best_cer = float("inf")
    last_improve_step_loss = 0
    last_improve_step_cer = 0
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
                last_improve_step_loss = global_step
                ckpt = Path(output_dir) / "models" / f"{pth_prefix}best.pth"
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                n_keys = save_trainable_checkpoint(model, ckpt)
                print(f"  -> best updated: {best_val:.4f} ({n_keys} keys)")

            # if not stage2 and global_step - last_improve_step_loss >= patience * val_every:
            if global_step - last_improve_step_loss >= patience * val_every:
                print(f"Early stop at step {global_step} (no val improve for {patience} times)")
                break

        # greedy decode
        if stage2 and global_step % greedy_every == 0:
            if val_subset_loader is None:
                val_subset_loader = val_loader  # デフォルトは val_loader
            greedy_results = validate_greedy(
                model, model_type, val_subset_loader, tokenizer, device,
                max_batches=decode_max_batches if decode_max_batches is not None else DECODE_MAX_BATCHES,
                max_gen_len=N_TEXT_CTX,
            )
            history.setdefault("greedy_step", []).append(global_step)
            history.setdefault("greedy_cer", []).append(greedy_results["greedy_cer"])
            history.setdefault("ja_ratio", []).append(greedy_results["ja_ratio"])
            print(f"[step {global_step}] greedy_cer={greedy_results['greedy_cer']:.4f}, ja_ratio={greedy_results['ja_ratio']:.4f}, empty_ratio={greedy_results['empty_ratio']:.4f}, n_samples={greedy_results['n_samples']}")

            if greedy_results["greedy_cer"] < best_cer:
                best_cer = greedy_results["greedy_cer"]
                last_improve_step_cer = global_step
                ckpt = Path(output_dir) / "models" / f"{pth_prefix}cer_best.pth"
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                n_keys = save_trainable_checkpoint(model, ckpt)
                print(f"  -> best updated: {best_cer:.4f} ({n_keys} keys)")

            # if global_step - last_improve_step_cer >= patience * greedy_every:
            #     print(f"Early stop at step {global_step} (no greedy improve for {patience} times)")
            #     break

        if save_every is not None and global_step % save_every == 0:
            ckpt = Path(output_dir) / "models" / f"{pth_prefix}step{global_step}.pth"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            n_keys = save_trainable_checkpoint(model, ckpt)
            print(f"Checkpoint saved at step {global_step} ({n_keys} keys)")

    pbar.close()

    finish_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.rename(Path(output_dir) / "models" / f"{pth_prefix}best.pth", Path(output_dir) / "models" / f"{pth_prefix}best_{finish_time}.pth")
    if stage2:
        os.rename(Path(output_dir) / "models" / f"{pth_prefix}cer_best.pth", Path(output_dir) / "models" / f"{pth_prefix}cer_best_{finish_time}.pth")

    # JSON 保存 + グラフ
    fig_dir = Path(output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with open(fig_dir / f"{pth_prefix}loss_history_{finish_time}.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_loss_history(history, pth_prefix, fig_dir, finish_time)

    return history, finish_time

def plot_loss_history(history, pth_prefix, output_dir, finish_time):
    plt.figure(figsize=(10, 5))
    if history["train_step"]:
        plt.plot(history["train_step"], history["train_loss"], label="Train (avg50)", alpha=0.8)
    if history["val_step"]:
        plt.plot(history["val_step"], history["val_loss"], label="Val", marker="o")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve: {pth_prefix}")
    plt.legend()
    plt.savefig(output_dir / f"{pth_prefix}loss_curve_{finish_time}.png")
    plt.close()

    if pth_prefix.endswith("STAGE2_"):
        plt.figure(figsize=(10, 5))
        if history["greedy_step"]:
            plt.plot(history["greedy_step"], history["greedy_cer"], label="Greedy", marker="o")
        plt.xlabel("Step")
        plt.ylabel("CER")
        plt.title(f"Greedy Decode CER Curve: {pth_prefix}")
        plt.legend()
        plt.savefig(output_dir / f"{pth_prefix}cer_curve_{finish_time}.png")
        plt.close()