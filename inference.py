import math, torch, glob, re, os
import sacrebleu
import torch.nn.functional as F
from functools import partial
from model.transformer import Transformer
from tqdm import tqdm
from train.data_loading import load_wmt14
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

def load_averaged_model(model, model_paths, device):
    avg_state = None
    for path in model_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state = ckpt["model"]
        if avg_state is None:
            avg_state = {
                k: (v.float().clone() if v.is_floating_point() else v.clone())
                for k, v in state.items()
            }
        else:
            for k,v in state.items():
                if v.is_floating_point():
                    avg_state[k] += v.float()

    n = len(model_paths)
    for k, v in avg_state.items():
        if v.is_floating_point():
            avg_state[k] /= n

    model.load_state_dict(avg_state)
    model.to(device)
    model.eval()
    return model

def get_last_k_ckpts(ckpt_dir, k=5):
    files = glob.glob(os.path.join(ckpt_dir, "checkpoint_step_*.pt"))
    files.sort(key=lambda p: int(re.search(r"checkpoint_step_(\d+)\.pt$", p).group(1)))
    return files[-k:]

def collate_infer(samples, pad_id):
    src_list, tgt_list = zip(*samples)
    src_padded = pad_sequence(src_list, batch_first=True, padding_value=pad_id)
    src_mask = (src_padded != pad_id).unsqueeze(1).unsqueeze(2)
    return src_padded, src_mask, list(tgt_list)

def encode(model, src, src_mask):
    x = model.src_embed(src) * math.sqrt(model.embed_dim)
    x = model.pe(x)
    return model.encoder(x, src_mask)

def decode_last_logits(model, ys, memory, tgt_mask, src_mask):
    x = model.tgt_embed(ys) * math.sqrt(model.embed_dim)
    x = model.pe(x)
    dec_out = model.decoder(x, memory, tgt_mask, src_mask)
    return model.out_proj(dec_out[:, -1, :])

@torch.no_grad()

def beam_search(model, src, src_mask, bos_id, eos_id, pad_id,
                beam_size=4, alpha=0.6, max_len=None, use_bf16=True):
    device = src.device
    B, S = src.shape
    if max_len is None:
        max_len = S + 50

    def length_penalty(length):
        return ((5.0 + length) / 6.0) ** alpha

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        memory = encode(model, src, src_mask)
    memory = memory.repeat_interleave(beam_size, dim=0)
    src_mask_exp = src_mask.repeat_interleave(beam_size, dim=0)

    ys = torch.full((B, beam_size, 1), bos_id, dtype=torch.long, device=device)
    beam_scores = torch.full((B, beam_size), -1e9, dtype=torch.float32, device=device)
    beam_scores[:, 0] = 0.0

    finished_hyps = [[] for _ in range(B)]
    is_done = [False] * B
    vocab_size = model.out_proj.out_features

    for step in range(1, max_len+1):
        cur_len = ys.size(2)
        tgt_mask = torch.tril(torch.ones((1,1,cur_len, cur_len), dtype=torch.bool, device=device))
    
        ys_flat = ys.reshape(B * beam_size, cur_len)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = decode_last_logits(model, ys_flat, memory, tgt_mask, src_mask_exp)
        log_probs = F.log_softmax(logits.float(), dim=-1).view(B, beam_size, vocab_size)
        log_probs[:,:,pad_id] = -1e9

        cand_scores = (beam_scores.unsqueeze(-1) + log_probs).view(B, beam_size * vocab_size)
        top_scores, top_indices = torch.topk(cand_scores, k=2 * beam_size, dim=-1)
        parent_beams = top_indices // vocab_size
        next_tokens = top_indices % vocab_size

        new_scores = torch.full((B, beam_size), -1e9, dtype=torch.float32, device=device)
        new_parents = torch.zeros((B, beam_size), dtype=torch.long, device=device)
        new_tokens = torch.full((B, beam_size), pad_id, dtype=torch.long, device=device)

        lp_cur = length_penalty(step)
        lp_max = length_penalty(max_len)

        for b in range(B):
            if is_done[b]:
                continue
            alive_cnt = 0
            for rank in range(2 * beam_size):
                tok = next_tokens[b, rank].item()
                score = top_scores[b, rank].item()
                p_beam = parent_beams[b, rank].item()

                if tok == eos_id:
                    if rank < beam_size:
                        finished_hyps[b].append((score / lp_cur, ys[b, p_beam].tolist() + [eos_id]))
                else:
                    if alive_cnt < beam_size:
                        new_scores[b, alive_cnt] = score
                        new_parents[b, alive_cnt] = p_beam
                        new_tokens[b, alive_cnt] = tok
                        alive_cnt += 1
                if alive_cnt == beam_size and rank >= beam_size -1:
                    break

            if len(finished_hyps[b]) >= beam_size:
                finished_hyps[b].sort(key=lambda x:x[0], reverse=True)
                worst_top_k = finished_hyps[b][beam_size-1][0]
                best_alive_upper = new_scores[b,0].item() / lp_max
                if best_alive_upper <= worst_top_k:
                    is_done[b] = True

        gather_idx = new_parents.unsqueeze(-1).expand(B, beam_size, cur_len)
        ys = torch.gather(ys, dim=1, index=gather_idx)
        ys = torch.cat([ys, new_tokens.unsqueeze(-1)], dim=-1)
        beam_scores = new_scores

        if all(is_done):
            break

    results = []
    for b in range(B):
        if finished_hyps[b]:
            results.append(max(finished_hyps[b], key=lambda x: x[0])[1])
        else:
            results.append(ys[b,0].tolist())
    return results


def ids_to_text(token_ids, tokenizer, bos_id, eos_id, pad_id):
    cleaned = []
    for tid in token_ids:
        if tid == bos_id:
            continue
        if tid == eos_id:
            break
        if tid == pad_id:
            continue
        cleaned.append(tid)
    return tokenizer.decode(cleaned, skip_special_tokens=True).strip()
    

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, val_ds, test_ds, tokenizer = load_wmt14()
    pad_id = tokenizer.token_to_id("<pad>")
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    assert all(x is not None for x in [pad_id, bos_id, eos_id])

    model = Transformer(vocab_size=tokenizer.get_vocab_size(), embed_dim=512)
    ckpt_paths = get_last_k_ckpts(r"D:/transformer_checkpoints", k=5)
    model = load_averaged_model(model, ckpt_paths, device)

    loader = DataLoader(
        test_ds,
        batch_size=32,
        shuffle=False,
        collate_fn=partial(collate_infer, pad_id=pad_id),
    )

    hyps, refs = [],[]
    for src, src_mask, tgt_list in tqdm(loader, desc="Beam Search"):
        src = src.to(device)
        src_mask = src_mask.to(device)
        pred_batch = beam_search(
            model, src, src_mask,
            bos_id=bos_id, eos_id=eos_id, pad_id=pad_id,
            beam_size=4, alpha=0.6, use_bf16=(device.type == "cuda"),
        )
        for pred_ids, tgt_tensor, in zip(pred_batch, tgt_list):
            hyps.append(ids_to_text(pred_ids, tokenizer, bos_id, eos_id, pad_id))
            refs.append(ids_to_text(tgt_tensor.tolist(), tokenizer, bos_id, eos_id, pad_id))

    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    print("\n" + bleu.format())