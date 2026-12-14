# -*- coding: utf-8 -*-
"""
知识蒸馏 (apt distill): 本地教师模型 -> 学生模型, logit 蒸馏

损失 = alpha * T^2 * KL(softmax(teacher/T) || softmax(student/T)) + beta * CE(student, 下一个 token)
只在非补齐位置上计算; 位置 t 的输出对应 token t+1 (和 apt train 的语言模型损失一致)。
教师和学生必须使用同一个词表, 否则 logit 对不上。
"""
import json
import math
import os
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from apt.trainops.engine.trainer import TRAIN_MAX_SEQ_LEN


def small_student_config(teacher_config, learning_rate=3e-5):
    """没给学生模型时新建的小模型: 和教师同词表, 宽度/层数缩小"""
    from apt.core.config.apt_config import APTConfig
    return APTConfig(
        vocab_size=teacher_config.vocab_size,
        d_model=256,
        d_ff=1024,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        max_seq_len=TRAIN_MAX_SEQ_LEN,
        dropout=0.1,
        base_lr=learning_rate,
    )


def _same_vocab(tok_a, tok_b, probe_texts: List[str]) -> bool:
    if tok_a.vocab_size != tok_b.vocab_size:
        return False
    return all(list(tok_a.encode(t)) == list(tok_b.encode(t)) for t in probe_texts[:20])


def _forward_logits(model, ids, pad_mask):
    # 和 trainer.train_model 相同的调用方式
    return model(src_tokens=ids, tgt_tokens=ids, src_key_padding_mask=pad_mask, src_mask=None)


def distill_loss(student_logits, teacher_logits, ids, pad_mask, temperature, alpha, beta):
    """返回 (总损失, KD 部分, CE 部分); 在错位后的非补齐位置上平均"""
    s = student_logits[:, :-1, :].float()
    t = teacher_logits[:, :-1, :].float()
    labels = ids[:, 1:]
    valid = ~pad_mask[:, 1:]
    n = valid.sum().clamp(min=1)

    kl = F.kl_div(F.log_softmax(s / temperature, dim=-1), F.log_softmax(t / temperature, dim=-1),
                  reduction='none', log_target=True).sum(-1)
    kd = (kl * valid).sum() / n * (temperature ** 2)
    ce = F.cross_entropy(s.reshape(-1, s.size(-1)), labels.masked_fill(~valid, -100).reshape(-1),
                         ignore_index=-100)
    return alpha * kd + beta * ce, kd, ce


def distill_model(student, teacher, tokenizer, texts: List[str], save_path: str, student_config,
                  epochs: int = 3, batch_size: int = 8, learning_rate: float = 3e-5,
                  temperature: float = 4.0, alpha: float = 0.7, beta: float = 0.3,
                  device: Optional[str] = None, logger=None):
    from apt.trainops.checkpoints.checkpoint import save_model

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    student.to(device).train()
    teacher.to(device).eval()
    teacher.requires_grad_(False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    encoded = [torch.tensor(list(tokenizer.encode(t, max_length=TRAIN_MAX_SEQ_LEN, truncation=True)))
               for t in texts]
    encoded = [e for e in encoded if e.numel() >= 2]
    if not encoded:
        raise ValueError("没有长度 >= 2 个 token 的训练文本")

    def collate(batch):
        return torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=pad_id)

    loader = DataLoader(encoded, batch_size=batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=0.01)
    use_amp = device == 'cuda'

    def log(msg):
        print(msg)
        if logger:
            logger.info(msg)

    log(f"蒸馏: {len(encoded)} 条文本, 每轮 {len(loader)} 个 batch, T={temperature}, alpha={alpha}, beta={beta}")
    history = {'loss': [], 'kd': [], 'ce': []}
    best = math.inf
    saved_epoch = None
    for epoch in range(epochs):
        tot = tot_kd = tot_ce = 0.0
        for ids in loader:
            ids = ids.to(device)
            pad_mask = ids == pad_id
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                with torch.no_grad():
                    t_logits = _forward_logits(teacher, ids, pad_mask)
                s_logits = _forward_logits(student, ids, pad_mask)
            loss, kd, ce = distill_loss(s_logits, t_logits, ids, pad_mask, temperature, alpha, beta)
            if not torch.isfinite(loss):
                raise RuntimeError(f"第 {epoch + 1} 轮出现非有限损失: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            tot += loss.item(); tot_kd += kd.item(); tot_ce += ce.item()
        nb = len(loader)
        avg, avg_kd, avg_ce = tot / nb, tot_kd / nb, tot_ce / nb
        history['loss'].append(avg); history['kd'].append(avg_kd); history['ce'].append(avg_ce)
        log(f"Epoch {epoch + 1}/{epochs}: loss={avg:.4f} (KD={avg_kd:.4f}, CE={avg_ce:.4f})")
        if avg < best:
            best = avg
            save_model(student, tokenizer, path=save_path, config=student_config)  # 失败直接抛错
            saved_epoch = epoch + 1
            log(f"✓ 最佳学生模型已保存到 {save_path}")

    with open(os.path.join(save_path, 'training_history.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    return student, {'best_loss': best, 'saved_epoch': saved_epoch, 'history': history}
