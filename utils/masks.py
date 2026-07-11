import torch
from typing import Tuple

def create_padding_mask(seq: torch.Tensor, pad_id: int) -> torch.Tensor:
    return (seq == pad_id).unsqueeze(1).unsqueeze(2)

def create_look_ahead_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones((seq_len, seq_len), device=device), diagonal=1).bool()

def create_masks(src: torch.Tensor, tgt: torch.Tensor, src_pad_id: int, tgt_pad_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enc_mask = create_padding_mask(src, src_pad_id)
    dec_cross_mask = create_padding_mask(src, src_pad_id)
    tgt_pad_mask = create_padding_mask(tgt, tgt_pad_id)
    look_ahead_mask = create_look_ahead_mask(tgt.size(1), tgt.device)
    dec_self_mask = tgt_pad_mask | look_ahead_mask
    return enc_mask, dec_self_mask, dec_cross_mask
