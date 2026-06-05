import os
import sys
import re
from pathlib import Path
import json
import torch
import whisper
from whisper.tokenizer import get_tokenizer
import jiwer
from tqdm import tqdm

from src.config import DEVICE, INPUT_DIR, OUTPUT_DIR, MODEL_NAME, N_TEXT_CTX, WITH_TIMESTAMP_TOKENS
from src.dataset import get_dataloaders
from src.model import WhisperSETypeA, WhisperSETypeB, WhisperSETypeC, load_trainable_checkpoint
from src.inference import greedy_decode, tokens_to_text, decode_labels_row

# 評価時のバッチサイズ
BATCH_SIZE = 12
NUM_WORKERS = 16

def find_latest_model(model_dir: Path | str, type: str) -> tuple[Path, str]:
    """
    最新のモデルファイルとその保存日時を返す
    Args:
        model_dir: モデルファイルが保存されているディレクトリ
        type: モデルの種類 (A, B, C)

    Returns:
        latest_model_path: Path (ex: model_dir/type_best_20260604_123456.pth)
        finish_time: str (モデルの保存日時; ex: 20260604_123456)
    """
    model_paths = sorted(list(Path(model_dir).glob(f"*{type}*best_*.pth")), reverse=True)
    if len(model_paths) == 0:
        raise FileNotFoundError(f"No model files found in {model_dir} for type {type}")
    latest_model_path = model_paths[0]
    finish_time = "_".join(latest_model_path.stem.split("_")[-2:])
    return latest_model_path, finish_time

def evaluate(type: str, model_path: str | None = None):
    tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")
    test_loader = get_dataloaders(f"{INPUT_DIR}/test", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

    if type == "A":
        model = WhisperSETypeA().to(DEVICE)
    elif type == "B":
        model = WhisperSETypeB().to(DEVICE)
    elif type == "C":
        model = WhisperSETypeC().to(DEVICE)
    else:
        raise ValueError(f"Only 'A', 'B', or 'C' are allowed for type")

    if model_path is not None:
        latest_model_path = Path(model_path)
        run_id = "_".join(latest_model_path.stem.split("_")[-2:])
    else:
        latest_model_path, run_id = find_latest_model(f"{OUTPUT_DIR}/models", type)
    
    match = re.match(r"(.*)best.*\.pth", str(latest_model_path.name))
    if match:
        pth_prefix = match.group(1)
    print(pth_prefix)
    
    missing, unexpected = load_trainable_checkpoint(model, latest_model_path, DEVICE)
    print(f"Model loaded from {latest_model_path} (missing={len(missing)}, unexpected={len(unexpected)})")
    model.eval()
    
    records = []
    
    print("Evaluating on test dataset...")
    with torch.inference_mode():
        for batch in tqdm(test_loader, desc="Evaluating"):
            conversation_ids, start_secs, mel, emb, labels = batch
            mel = mel.to(DEVICE, non_blocking=True)
            emb = emb.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if type == "C":
                xa = model.encode(mel)
                emb_dec = model.downsample(emb.transpose(1, 2))
                emb_dec = model.linear(emb_dec.transpose(1, 2))
            else:
                xa = model.encode(mel, emb)
                emb_dec = emb  # greedy_decode では A/B は emb 未使用

            pred_token_lists = greedy_decode(model, type, xa, emb_dec, tokenizer, max_len=N_TEXT_CTX)
            pred_texts = [tokens_to_text(ids, tokenizer) for ids in pred_token_lists] # CER計算のために特殊トークンを除去
            ref_texts = [decode_labels_row(labels[i], tokenizer) for i in range(labels.size(0))]
            for i in range(len(pred_texts)):
                cid = conversation_ids[i]
                start_sec = start_secs[i]
                ref = ref_texts[i]
                hypo = pred_texts[i]
                records.append({
                    "chunk_id": f"{cid}_{start_sec}",
                    "conversation_id": cid,
                    "start_sec": start_sec,
                    "hypo": hypo,
                    "ref": ref,
                    "cer": jiwer.cer(ref, hypo),
                    "model_type": type,
                })

    os.makedirs(f"{OUTPUT_DIR}/eval", exist_ok=True)
    with open(f"{OUTPUT_DIR}/eval/{pth_prefix}_test_{run_id}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Evaluation results saved to {OUTPUT_DIR}/eval/{pth_prefix}_test_{run_id}.jsonl")

    all_refs = [record["ref"] for record in records]
    all_hypos = [record["hypo"] for record in records]
    final_cer = jiwer.cer(all_refs, all_hypos)
    
    print("\n" + "="*40)
    print(f"🎉 Evaluation Results")
    print(f"📊 Total Samples: {len(records)}")
    print(f"🔥 Final CER   : {final_cer * 100:.2f}%")
    print("="*40)

def evaluate_baseline():
    tokenizer = get_tokenizer(multilingual=True, language="ja", task="transcribe")
    test_loader = get_dataloaders(f"{INPUT_DIR}/test", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

    model = whisper.load_model(MODEL_NAME).to(DEVICE)
    model.eval()
    records = []
    print("Evaluating on test dataset...")
    with torch.inference_mode():
        for batch in tqdm(test_loader, desc="Evaluating"):
            conversation_ids, start_secs, mel, emb, labels = batch
            mel = mel.to(DEVICE, non_blocking=True)
            emb = emb.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            options = whisper.DecodingOptions(language="ja", task="transcribe", without_timestamps=not WITH_TIMESTAMP_TOKENS)
            results = whisper.decode(model, mel, options=options)
            if not isinstance(results, list):
                results = [results]
            pred_texts = [result.text for result in results]
            ref_texts = [decode_labels_row(labels[i], tokenizer) for i in range(labels.size(0))]
            for i in range(len(pred_texts)):
                cid = conversation_ids[i]
                start_sec = start_secs[i]
                ref = ref_texts[i]
                hypo = pred_texts[i]
                records.append({
                    "chunk_id": f"{cid}_{start_sec}",
                    "conversation_id": cid,
                    "start_sec": start_sec,
                    "hypo": hypo,
                    "ref": ref,
                    "cer": jiwer.cer(ref, hypo),
                    "model_type": MODEL_NAME,
                })

    os.makedirs(f"{OUTPUT_DIR}/eval", exist_ok=True)
    with open(f"{OUTPUT_DIR}/eval/{MODEL_NAME}_test.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Baseline evaluation results saved to {OUTPUT_DIR}/eval/{MODEL_NAME}_test.jsonl")

    all_refs = [record["ref"] for record in records]
    all_hypos = [record["hypo"] for record in records]
    final_cer = jiwer.cer(all_refs, all_hypos)
    
    print("\n" + "="*40)
    print(f"🎉 Baseline Evaluation Results")
    print(f"📊 Total Samples: {len(records)}")
    print(f"🔥 Final CER   : {final_cer * 100:.2f}%")
    print("="*40)

def evaluate_from_file(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    all_refs = [record["ref"] for record in records]
    all_hypos = [record["hypo"] for record in records]
    final_cer = jiwer.cer(all_refs, all_hypos)
    print(f"Final CER: {final_cer * 100:.2f}%")


if __name__ == "__main__":
    type = sys.argv[1]
    if type == "orig":
        evaluate_baseline()
    elif type == "file":
        evaluate_from_file(sys.argv[2])
    else:
        model_path = sys.argv[2] if len(sys.argv) > 2 else None
        evaluate(type=type, model_path=model_path)