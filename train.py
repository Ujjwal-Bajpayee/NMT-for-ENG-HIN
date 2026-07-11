import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import Config
from tokenizer import SentencePieceTokenizer
from dataset import get_dataloader
from model import Transformer
from utils.masks import create_masks
from utils.metrics import compute_bleu, compute_rouge, compute_perplexity
from utils.checkpoint import save_checkpoint, load_checkpoint

import math
from torch.optim.lr_scheduler import LambdaLR

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
    return LambdaLR(optimizer, lr_lambda)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def validate(
    model: nn.Module,
    dataloader: DataLoader,
    src_tokenizer: SentencePieceTokenizer,
    tgt_tokenizer: SentencePieceTokenizer,
    config: Config,
    epoch: int,
) -> tuple[float, float, dict[str, float], float]:
    model.eval()
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing, ignore_index=tgt_tokenizer.pad_id)
    predictions = []
    references = []
    sources = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            src_tokens, tgt_input, tgt_label = [t.to(config.device) for t in batch]
            enc_mask, dec_self_mask, dec_cross_mask = create_masks(
                src_tokens, tgt_input, src_tokenizer.pad_id, tgt_tokenizer.pad_id
            )
            if config.mixed_precision:
                with autocast():
                    logits = model(src_tokens, tgt_input, enc_mask, dec_self_mask)
                    loss = loss_fn(logits.view(-1, logits.size(-1)), tgt_label.view(-1))
            else:
                logits = model(src_tokens, tgt_input, enc_mask, dec_self_mask)
                loss = loss_fn(logits.view(-1, logits.size(-1)), tgt_label.view(-1))
            total_loss += loss.item()
            src_mask = (src_tokens == src_tokenizer.pad_id).unsqueeze(1).unsqueeze(2)
            generated_ids = model.greedy_search(
                src_tokens, src_mask, config.max_seq_len, tgt_tokenizer.bos_id, tgt_tokenizer.eos_id
            )
            batch_preds = tgt_tokenizer.decode_batch(generated_ids.tolist())
            batch_refs = tgt_tokenizer.decode_batch(tgt_label.tolist())
            batch_srcs = src_tokenizer.decode_batch(src_tokens.tolist())
            predictions.extend(batch_preds)
            references.extend(batch_refs)
            sources.extend(batch_srcs)
    avg_loss = total_loss / len(dataloader)
    bleu_score = compute_bleu(predictions, references)
    rouge_scores = compute_rouge(predictions, references)
    perplexity = compute_perplexity(avg_loss)
    pred_file = config.checkpoint_dir / f"predictions_epoch_{epoch}.txt"
    with open(pred_file, "w", encoding="utf-8") as file:
        for src, ref, pred in zip(sources, references, predictions):
            file.write(f"Source: {src}\nReference: {ref}\nPrediction: {pred}\n" + "-" * 50 + "\n")
    return avg_loss, bleu_score, rouge_scores, perplexity

def train() -> None:
    config = Config()
    set_seed(config.seed)
    src_tokenizer = SentencePieceTokenizer(config.src_tokenizer_path)
    tgt_tokenizer = SentencePieceTokenizer(config.tgt_tokenizer_path)
    src_tokenizer.load()
    tgt_tokenizer.load()
    model = Transformer(
        src_vocab_size=src_tokenizer.vocab_size,
        tgt_vocab_size=tgt_tokenizer.vocab_size,
        src_pad_id=src_tokenizer.pad_id,
        tgt_pad_id=tgt_tokenizer.pad_id,
        d_model=config.d_model,
        nhead=config.nhead,
        num_encoder_layers=config.num_encoder_layers,
        num_decoder_layers=config.num_decoder_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        max_seq_len=config.max_seq_len,
    ).to(config.device)
    train_loader = get_dataloader(
        config.data_dir / "train.jsonl",
        src_tokenizer,
        tgt_tokenizer,
        config.max_seq_len,
        config.batch_size,
        shuffle=True,
    )
    val_loader = get_dataloader(
        config.data_dir / "val.jsonl",
        src_tokenizer,
        tgt_tokenizer,
        config.max_seq_len,
        config.batch_size,
        shuffle=False,
    )
    num_training_steps = (len(train_loader) * config.epochs) // config.accumulate_grad_batches
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    scheduler = get_cosine_schedule_with_warmup(optimizer, config.warmup_steps, num_training_steps)
    scaler = GradScaler() if config.mixed_precision else None
    checkpoint_path = config.checkpoint_dir / "checkpoint.pt"
    start_epoch = 0
    best_bleu = -1.0
    if checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path, config.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_bleu = checkpoint.get("best_bleu", -1.0)
        if "scaler_state_dict" in checkpoint and scaler is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing, ignore_index=tgt_tokenizer.pad_id)
    for epoch in range(start_epoch, config.epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}")
        for step, batch in enumerate(progress_bar):
            src_tokens, tgt_input, tgt_label = [t.to(config.device) for t in batch]
            enc_mask, dec_self_mask, dec_cross_mask = create_masks(
                src_tokens, tgt_input, src_tokenizer.pad_id, tgt_tokenizer.pad_id
            )
            if config.mixed_precision and scaler is not None:
                with autocast():
                    logits = model(src_tokens, tgt_input, enc_mask, dec_self_mask)
                    loss = loss_fn(logits.view(-1, logits.size(-1)), tgt_label.view(-1))
                    loss = loss / config.accumulate_grad_batches
                scaler.scale(loss).backward()
                if (step + 1) % config.accumulate_grad_batches == 0 or (step + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
            else:
                logits = model(src_tokens, tgt_input, enc_mask, dec_self_mask)
                loss = loss_fn(logits.view(-1, logits.size(-1)), tgt_label.view(-1))
                loss = loss / config.accumulate_grad_batches
                loss.backward()
                if (step + 1) % config.accumulate_grad_batches == 0 or (step + 1) == len(train_loader):
                    nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad)
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
            total_loss += loss.item() * config.accumulate_grad_batches
            progress_bar.set_postfix({"loss": loss.item() * config.accumulate_grad_batches})
        avg_train_loss = total_loss / len(train_loader)
        val_loss, val_bleu, val_rouge, val_ppl = validate(
            model, val_loader, src_tokenizer, tgt_tokenizer, config, epoch + 1
        )
        print(
            f"Epoch {epoch + 1} - Train Loss: {avg_train_loss:.4f} - Val Loss: {val_loss:.4f} - "
            f"Val BLEU: {val_bleu:.2f} - Val PPL: {val_ppl:.2f} - Val ROUGE-L: {val_rouge['rougeL']:.4f}"
        )
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_bleu": best_bleu,
        }
        save_checkpoint(state, config.checkpoint_dir, "checkpoint.pt")
        if val_bleu > best_bleu:
            best_bleu = val_bleu
            state["best_bleu"] = best_bleu
            save_checkpoint(state, config.checkpoint_dir, "best_model.pt")

if __name__ == "__main__":
    train()
