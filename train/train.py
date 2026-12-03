import os
import sys
import glob
import re
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.transformer import Transformer
from data_loading import load_wmt14
from Iterator import create_dataloader, collate_batch, Batch

class LabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing=0.1, pad_idx=0, vocab_size=37000):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction='sum')
        self.pad_idx = pad_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.vocab_size = vocab_size

    def forward(self, log_probs, target):
        assert log_probs.size(1) == self.vocab_size
        with torch.no_grad():
            true_dist = torch.full_like(log_probs, self.smoothing / (self.vocab_size - 2))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
            true_dist[:, self.pad_idx] = 0.0
            pad_mask = (target == self.pad_idx)
            if pad_mask.any():
                true_dist[pad_mask] = 0.0
        return self.criterion(log_probs, true_dist)

def noam_rate(step, d_model=512, factor=1.0, warmup=4000):
    if step == 0:
        step = 1
    return factor * (d_model ** -0.5) * min(step ** -0.5, step * warmup ** -1.5)

@torch.no_grad()
def evaluate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    use_bf16 = (device.type == 'cuda')

    for batch in val_loader:
        batch = batch.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            loss_sum = criterion(log_probs.reshape(-1, log_probs.size(-1)), batch.tgt_y.reshape(-1))
            total_loss += loss_sum.item()
            total_tokens += batch.ntokens.item()

    model.train()
    return total_loss / max(1, total_tokens)

def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step, best_val_loss):
    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': epoch,
        'global_step': global_step,
        'best_val_loss': best_val_loss
    }
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)

def _list_step_checkpoints(save_dir):
    if not save_dir or not os.path.isdir(save_dir):
        return []
    files = []
    for path in glob.glob(os.path.join(save_dir, "checkpoint_step_*.pt")):
        m = re.search(r"checkpoint_step_(\d+)\.pt$", os.path.basename(path))
        if m:
            files.append((int(m.group(1)), path))
    files.sort(key=lambda x: x[0])
    return files

def find_latest_checkpoint(save_dir):
    files = _list_step_checkpoints(save_dir)
    return files[-1][1] if files else None

def prune_old_checkpoints(save_dir, keep_last_k=5):
    if keep_last_k is None or keep_last_k <= 0:
        return
    files = _list_step_checkpoints(save_dir)
    for _, old_path in files[:-keep_last_k]:
        try:
            os.remove(old_path)
        except OSError:
            pass

def train(
        max_tokens=2500,
        accum_iter=10,
        max_steps=100000,
        epochs=None,
        warmup=4000,
        log_every=50,
        eval_every=1000,
        save_dir="./checkpoints",
        resume="auto",
        keep_last_k=5,
):
    if max_steps is None and epochs is None:
        raise ValueError("max_steps 和 epochs 不能同时为 None。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == 'cuda')

    train_ds, val_ds, _, tokenizer = load_wmt14()
    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id("<pad>")

    train_loader = create_dataloader(train_ds, max_tokens=max_tokens, shuffle=True, pad_id=pad_id, num_workers=2, pin_memory=use_bf16)

    val_loader = create_dataloader(val_ds, max_tokens=max_tokens, shuffle=False, pad_id=pad_id, num_workers=2, pin_memory=use_bf16)

    model = Transformer(vocab_size=vocab_size, embed_dim=512).to(device)
    criterion = LabelSmoothingLoss(smoothing=0.1, pad_idx=pad_id, vocab_size=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: noam_rate(step, d_model=512, factor=1.0, warmup=warmup))

    global_step = 0
    start_epoch = 1
    best_val_loss = float('inf')

    resume_path = None
    if resume == "auto" or resume is True:
        resume_path = find_latest_checkpoint(save_dir)
    elif isinstance(resume, str):
        if not os.path.isfile(resume):
            raise FileNotFoundError(f"指定的 checkpoint 不存在: {resume}")
        resume_path = resume

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        global_step = ckpt.get('global_step', 0)
        start_epoch = ckpt.get('epoch', 0) + 1
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        print(
            f"[Resume] Loaded {resume_path} | "
            f"global_step={global_step} | next_epoch={start_epoch} | "
            f"best_val_loss={best_val_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}"
        )

    if max_steps is not None and global_step >= max_steps:
        print(f"已达到目标步数 (global_step={global_step} >= max_steps={max_steps})，无需继续训练。")
        return

    log_loss_sum = 0.0
    log_tokens = 0
    t0 = time.time()

    def eval_and_save(cur_epoch):
        nonlocal best_val_loss
        val_loss = evaluate(model, val_loader, criterion, device)
        ppl = math.exp(min(val_loss, 20.0))
        print(f"Step {global_step:6d} | Validation Loss: {val_loss:.4f} | PPL: {ppl:.2f}")

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        save_checkpoint(
            os.path.join(save_dir, f"checkpoint_step_{global_step}.pt"),
            model, optimizer, scheduler, cur_epoch, global_step, best_val_loss
        )
        if is_best:
            save_checkpoint(
                os.path.join(save_dir, "best_model.pt"),
                model, optimizer, scheduler, cur_epoch, global_step, best_val_loss
            )
        prune_old_checkpoints(save_dir, keep_last_k=keep_last_k)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    epoch = start_epoch
    while True:
        if epochs is not None and epoch > epochs:
            break
        if max_steps is not None and global_step >= max_steps:
            break

        micro_count = 0

        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            loss_sum = criterion(log_probs.reshape(-1, vocab_size), batch.tgt_y.reshape(-1))
            loss = loss_sum / batch.ntokens

            (loss / accum_iter).backward()
            micro_count += 1

            log_loss_sum += loss_sum.item()
            log_tokens += batch.ntokens.item()

            if micro_count == accum_iter:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                micro_count = 0

                if global_step % log_every == 0:
                    elapsed = time.time() - t0
                    avg_loss = log_loss_sum / max(1, log_tokens)
                    lr = optimizer.param_groups[0]['lr']
                    tok_per_sec = log_tokens / max(1e-6, elapsed)
                    print(
                        f"Epoch {epoch} | Step {global_step:6d} | "
                        f"Avg Loss: {avg_loss:.4f} | LR: {lr:.2e} | {tok_per_sec:.0f} tok/s"
                    )
                    log_loss_sum, log_tokens, t0 = 0.0, 0, time.time()

                reached_max = (max_steps is not None and global_step >= max_steps)
                if global_step % eval_every == 0 or reached_max:
                    eval_and_save(epoch)

                if reached_max:
                    break

        if micro_count > 0 and (max_steps is None or global_step < max_steps):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            reached_max = (max_steps is not None and global_step >= max_steps)
            if global_step % eval_every == 0 or reached_max:
                eval_and_save(epoch)

        epoch += 1


def train_small_batch(
        num_samples=16,
        overfit_steps=250,
        warmup=30,
        lr_factor=0.02,
        smoke_batches=10,
        accum_iter=4,
        max_tokens=1024,
        log_every=50,
):
    """
    小批量训练验证函数，分两阶段证明模型与训练流程均正常工作：
    1. 因果掩码检查 + 单小批过拟合测试：验证前向、Mask、Loss、反向传播、梯度更新及学习能力；
    2. 训练全流程冒烟测试：验证 DataLoader 动态分批、梯度累积、末尾残余步、evaluate() 与 save_checkpoint()。
    """
    import tempfile

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda")
    print(f"[Small-Batch Test] Device: {device} | bf16: {use_bf16}")

    # 直接复用验证集（3000条，秒级加载），避免全量加载 392 万条训练集耗时
    _, val_ds, _, tokenizer = load_wmt14()
    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id("<pad>")
    assert pad_id is not None, "词表中未找到 <pad> token！"

    # ==================== 阶段 1：单小批过拟合测试 ====================
    print("\n=== 阶段 1：因果掩码检查 & 单小批过拟合测试 ===")
    samples = [val_ds[i] for i in range(num_samples)]
    batch = collate_batch(samples, pad_id=pad_id).to(device)
    print(
        f"固定小批量 shape -> src: {tuple(batch.src.shape)}, "
        f"tgt: {tuple(batch.tgt.shape)}, 有效预测 token 数: {batch.ntokens.item()}"
    )

    model = Transformer(vocab_size=vocab_size, embed_dim=512).to(device)
    criterion = LabelSmoothingLoss(smoothing=0.1, pad_idx=pad_id, vocab_size=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: noam_rate(step, d_model=512, factor=lr_factor, warmup=warmup),
    )

    # 1.1 因果掩码检查：修改 tgt 最后一个 token，前面位置的 logits 必须完全不变
    model.eval()
    with torch.no_grad():
        logits_orig = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        tgt_perturbed = batch.tgt.clone()
        tgt_perturbed[:, -1] = (tgt_perturbed[:, -1] + 1) % vocab_size
        tgt_mask_perturbed = Batch.make_tgt_mask(tgt_perturbed, pad_id)
        logits_perturbed = model(batch.src, tgt_perturbed, batch.src_mask, tgt_mask_perturbed)
        max_causal_diff = (logits_orig[:, :-1, :] - logits_perturbed[:, :-1, :]).abs().max().item()
    print(f"因果掩码校验 (改动末位后前序 logits 最大偏差): {max_causal_diff:.2e}")
    assert max_causal_diff < 1e-5, f"因果掩码疑似泄漏！最大偏差 = {max_causal_diff}"

    # 1.2 在固定小批量上迭代训练，验证 loss 显著下降且准确率趋近 100%
    model.train()
    init_loss = None
    t0 = time.time()
    for step in range(1, overfit_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        loss_sum = criterion(log_probs.reshape(-1, vocab_size), batch.tgt_y.reshape(-1))
        loss = loss_sum / batch.ntokens

        assert torch.isfinite(loss), f"Step {step} 出现非有限 loss: {loss.item()}"
        loss.backward()

        # 首步检查所有可训练参数均收到合法梯度
        if step == 1:
            init_loss = loss.item()
            no_grad_params = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
            non_finite_grads = [
                name for name, p in model.named_parameters()
                if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            assert not no_grad_params, f"以下参数没有收到梯度: {no_grad_params}"
            assert not non_finite_grads, f"以下参数梯度出现 NaN/Inf: {non_finite_grads}"
            print(f"首步梯度检查通过：全部 {sum(1 for p in model.parameters() if p.requires_grad)} 个参数张量梯度正常。")

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
        optimizer.step()
        scheduler.step()

        if step == 1 or step % log_every == 0 or step == overfit_steps:
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                valid_mask = (batch.tgt_y != pad_id)
                acc = (preds[valid_mask] == batch.tgt_y[valid_mask]).float().mean().item()
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"Step {step:3d}/{overfit_steps} | Loss: {loss.item():.4f} | "
                f"Token Acc: {acc * 100:6.2f}% | GradNorm: {grad_norm:6.2f} | LR: {lr:.2e}"
            )

    # 1.3 eval 模式下评估最终过拟合结果并展示解码样例
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        final_loss = (criterion(log_probs.reshape(-1, vocab_size), batch.tgt_y.reshape(-1)) / batch.ntokens).item()
        preds = logits.argmax(dim=-1)
        valid_mask = (batch.tgt_y != pad_id)
        final_acc = (preds[valid_mask] == batch.tgt_y[valid_mask]).float().mean().item()

    elapsed_overfit = time.time() - t0
    print(
        f"过拟合结果 (耗时 {elapsed_overfit:.1f}s): "
        f"Loss {init_loss:.4f} -> {final_loss:.4f} | Eval Token Acc: {final_acc * 100:.2f}%"
    )
    sample_valid_len = (batch.tgt_y[0] != pad_id).sum().item()
    print("样例 0 真实目标:", tokenizer.decode(batch.tgt_y[0, :sample_valid_len].tolist()))
    print("样例 0 模型预测:", tokenizer.decode(preds[0, :sample_valid_len].tolist()))
    assert final_loss < 0.5 and final_acc > 0.95, (
        f"过拟合未达预期！final_loss={final_loss:.4f}, final_acc={final_acc:.4f}"
    )

    # ==================== 阶段 2：端到端训练流程冒烟测试 ====================
    print("\n=== 阶段 2：DataLoader + 梯度累积 + evaluate + save_checkpoint 冒烟测试 ===")
    mini_loader = create_dataloader(
        val_ds, max_tokens=max_tokens, shuffle=True, pad_id=pad_id, num_workers=2, pin_memory=use_bf16
    )
    val_loader = create_dataloader(
        val_ds, max_tokens=max_tokens, shuffle=False, pad_id=pad_id, num_workers=2, pin_memory=use_bf16
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_count = 0
    step_updates = 0
    for idx, mb in enumerate(mini_loader, start=1):
        mb = mb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(mb.src, mb.tgt, mb.src_mask, mb.tgt_mask)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        loss_sum = criterion(log_probs.reshape(-1, vocab_size), mb.tgt_y.reshape(-1))
        loss = loss_sum / mb.ntokens
        (loss / accum_iter).backward()
        micro_count += 1

        if micro_count == accum_iter:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step_updates += 1
            micro_count = 0

        if idx >= smoke_batches:
            break

    # 覆盖 epoch 末尾残余 micro-batch 分支
    if micro_count > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step_updates += 1

    val_loss = evaluate(model, val_loader, criterion, device)
    assert math.isfinite(val_loss), f"evaluate() 返回非有限值: {val_loss}"
    print(
        f"DataLoader 冒烟测试通过：处理 {smoke_batches} 个 micro-batch (含残余步共更新 {step_updates} 次) | "
        f"全量 Val Loss: {val_loss:.4f}"
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = os.path.join(tmp_dir, "smoke_test_ckpt.pt")
        save_checkpoint(ckpt_path, model, optimizer, scheduler, epoch=1, global_step=step_updates, best_val_loss=val_loss)
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        required_keys = {"model", "optimizer", "scheduler", "epoch", "global_step", "best_val_loss"}
        assert required_keys.issubset(loaded.keys()), f"Checkpoint 缺少字段: {required_keys - set(loaded.keys())}"
        print(f"Checkpoint 保存与加载校验通过：{os.path.getsize(ckpt_path) / (1024 ** 2):.1f} MB")

    print("\n[PASS] 所有小批量训练与端到端流程验证全部通过！")


if __name__ == "__main__":
    train(
        max_steps=100000,
        save_dir=r"D:\transformer_checkpoints",
        resume="auto",
        keep_last_k=5,
    )

