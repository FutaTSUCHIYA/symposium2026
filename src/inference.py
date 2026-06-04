import torch

from src.config import N_TEXT_CTX, MAX_REPEATS, MIN_TEXT_TOKENS_LENGTH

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