import os
import sys
from pathlib import Path
import json
import torch
import whisper
from whisper.tokenizer import get_tokenizer
import jiwer
from tqdm import tqdm

from src.config import DEVICE, INPUT_DIR, OUTPUT_DIR, MODEL_NAME, N_TEXT_CTX, MAX_REPEATS, MIN_TEXT_TOKENS_LENGTH, WITH_TIMESTAMP_TOKENS
from src.dataset import get_dataloaders
from src.model import WhisperSETypeA, WhisperSETypeB, WhisperSETypeC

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
    model_paths = sorted(list(Path(model_dir).glob(f"*{type}_best_*.pth")), reverse=True)
    if len(model_paths) == 0:
        raise FileNotFoundError(f"No model files found in {model_dir} for type {type}")
    latest_model_path = model_paths[0]
    finish_time = "_".join(latest_model_path.stem.split("_")[-2:])
    return latest_model_path, finish_time

def tokens_to_text(token_ids: list[int], tokenizer) -> str:
    """
    先頭のプロンプトとEOTを除いたトークンIDリストをテキストに変換する
    """
    prompt_len = len(tokenizer.sot_sequence_including_notimestamps)
    # EOT 以降は捨てる
    if tokenizer.eot in token_ids:
        token_ids = token_ids[: token_ids.index(tokenizer.eot)]
    # 先頭プロンプトを除く
    token_ids = token_ids[prompt_len:]
    return tokenizer.decode(token_ids)

def apply_early_step_filter(logits, tokens, tokenizer, min_tokens_length: int):
    """
    序盤のステップで空白トークンとピリオドとEOTと非音声トークンを抑制する（min_tokens_length - sample_begin回目のステップまで有効）
    """
    vocab_size = logits.shape[-1]
    suppress = [t for t in tokenizer.encode(" ") + tokenizer.encode(".") + [tokenizer.eot] + list(tokenizer.non_speech_tokens) if 0 <= t < vocab_size]
    if tokens.shape[1] < min_tokens_length:
        logits = logits.clone()
        logits[:, -1, suppress] = -float("inf")
    return logits

@torch.inference_mode()
def greedy_decode(model, type, xa, emb, tokenizer, max_len: int = N_TEXT_CTX):
    """
    xa: (B, n_mels, T), emb: TypeCのみ使用(B, T, 1280)
    戻り値: List[List[int]]  （各サンプルのトークン ID、初期列〜EOT まで）
    """
    B = xa.shape[0]
    device = xa.device
    eot = tokenizer.eot
    initial = tokenizer.sot_sequence_including_notimestamps
    sample_begin = len(initial)
    tokens = torch.tensor([initial] * B, device=device, dtype=torch.long)
    suppress_tokens = list(tokenizer.non_speech_tokens)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    # Whisper 本家と同様に KV Cache を使用して推論を高速化
    kv_cache, hooks = model.pretrained_model.install_kv_cache_hooks()
    try:
        for _ in range(max_len - tokens.shape[1]):
            # 2回目以降は最後の1トークンだけ（Whisper 本家と同じ）
            decode_tokens = tokens if tokens.shape[1] <= sample_begin else tokens[:, -1:]
            if type == "C":
                logits = model.decode(decode_tokens, xa, emb, kv_cache=kv_cache)
            else:
                logits = model.decode(decode_tokens, xa, kv_cache=kv_cache)
            logits = apply_early_step_filter(logits, tokens, tokenizer, sample_begin + MIN_TEXT_TOKENS_LENGTH) # cat前のtokensにフィルタを適用(2ループ目以降はlen(tokens) > sample_beginなので適用されないはず)
            step_logits = logits[:, -1, :]
            step_logits[:, suppress_tokens] = -float("inf") # 非音声トークンを抑制
            next_id = step_logits.argmax(dim=-1) # 最後の位置だけ使う
            next_id = torch.where(finished, eot, next_id)
            tokens = torch.cat([tokens, next_id.unsqueeze(1)], dim=1)
            # 同一トークンの連続回数がMAX_REPEATSを超えたら終了
            for i in range(B):
                last_ids = tokens[i, -MAX_REPEATS:]
                if last_ids.unique().numel() == 1 and last_ids[0] != eot:
                    finished[i] = True
            # EOTが出たら終了
            finished |= next_id == eot
            if finished.all():
                break
    finally:
        for hook in hooks:
            hook.remove()

    # print(f"generated length: {tokens.shape[1]}")
    out = []
    for i in range(B):
        row = tokens[i].tolist()
        # 最初の EOT まで（含むかは decode 方針次第。skip_special_tokens なら含めてもよい）
        if eot in row:
            row = row[: row.index(eot) + 1]
        out.append(row)
    return out

def decode_labels_row(row, tokenizer):
    """
    ラベルファイルの1行をテキストに変換する（CER計算用に特殊トークンを除去）
    """
    ids = row[row != -100].tolist()
    return tokens_to_text(ids, tokenizer)

def evaluate(type: str):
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

    latest_model_path, run_id = find_latest_model(f"{OUTPUT_DIR}/models", type)
    model.load_state_dict(torch.load(latest_model_path, map_location=DEVICE))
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
                emb = model.downsample(emb.transpose(1, 2))
                emb = model.linear(emb.transpose(1, 2))
            else:
                xa = model.encode(mel, emb)

            pred_token_lists = greedy_decode(model, type, xa, emb, tokenizer, max_len=N_TEXT_CTX)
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
    with open(f"{OUTPUT_DIR}/eval/{type}_test_{run_id}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Evaluation results saved to {OUTPUT_DIR}/eval/{type}_test_{run_id}.jsonl")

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
        evaluate(type=type)