import torch
import torch.nn as nn
from model.embeddings import TokenEmbeddings
from model.positional_encoding import PositionalEncoding
from model.encoder import Encoder
from model.decoder import Decoder
from utils.masks import create_look_ahead_mask, create_padding_mask

class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_pad_id: int,
        tgt_pad_id: int,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 5000,
    ) -> None:
        super().__init__()
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id
        self.src_embed = TokenEmbeddings(src_vocab_size, d_model)
        self.tgt_embed = TokenEmbeddings(tgt_vocab_size, d_model)
        self.src_pos = PositionalEncoding(d_model, dropout, max_seq_len)
        self.tgt_pos = PositionalEncoding(d_model, dropout, max_seq_len)
        self.encoder = Encoder(d_model, nhead, dim_feedforward, num_encoder_layers, dropout)
        self.decoder = Decoder(d_model, nhead, dim_feedforward, num_decoder_layers, dropout)
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self.generator.weight = self.tgt_embed.embedding.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.src_pos(self.src_embed(src)), src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        self_mask: torch.Tensor,
        cross_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.decoder(self.tgt_pos(self.tgt_embed(tgt)), enc_output, self_mask, cross_mask)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        enc_output = self.encode(src, src_mask)
        dec_output = self.decode(tgt, enc_output, tgt_mask, src_mask)
        return self.generator(dec_output)

    def greedy_search(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor,
        max_len: int,
        bos_id: int,
        eos_id: int,
    ) -> torch.Tensor:
        batch_size = src.size(0)
        enc_output = self.encode(src, src_mask)
        ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=src.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)
        for _ in range(max_len - 1):
            tgt_mask = create_padding_mask(ys, self.tgt_pad_id) | create_look_ahead_mask(ys.size(1), ys.device)
            dec_out = self.decode(ys, enc_output, tgt_mask, src_mask)
            logits = self.generator(dec_out[:, -1])
            next_word = torch.argmax(logits, dim=-1)
            next_word = torch.where(finished, torch.tensor(self.tgt_pad_id, device=src.device), next_word)
            ys = torch.cat([ys, next_word.unsqueeze(-1)], dim=-1)
            finished = finished | (next_word == eos_id)
            if finished.all():
                break
        return ys

    def beam_search(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor,
        max_len: int,
        bos_id: int,
        eos_id: int,
        beam_size: int = 4,
        repetition_penalty: float = 1.5,
    ) -> torch.Tensor:
        batch_size = src.size(0)
        outputs = []
        for i in range(batch_size):
            single_src = src[i : i + 1]
            single_mask = src_mask[i : i + 1]
            enc_output = self.encode(single_src, single_mask)
            beams = [(0.0, [bos_id])]
            completed = []
            for _ in range(max_len - 1):
                candidates = []
                for score, seq in beams:
                    if seq[-1] == eos_id:
                        completed.append((score, seq))
                        continue
                    tgt = torch.tensor([seq], dtype=torch.long, device=src.device)
                    tgt_mask = create_padding_mask(tgt, self.tgt_pad_id) | create_look_ahead_mask(tgt.size(1), tgt.device)
                    dec_out = self.decode(tgt, enc_output, tgt_mask, single_mask)
                    logits = self.generator(dec_out[:, -1])
                    log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
                    
                    # Apply repetition penalty to log_probs
                    for idx in set(seq):
                        if idx not in {self.tgt_pad_id, bos_id, eos_id}:
                            log_probs[idx] -= repetition_penalty
                            
                    top_vals, top_inds = torch.topk(log_probs, beam_size)
                    for val, ind in zip(top_vals, top_inds):
                        candidates.append((score + val.item(), seq + [ind.item()]))
                if not candidates:
                    break
                candidates.sort(key=lambda x: x[0], reverse=True)
                beams = candidates[:beam_size]
            if completed:
                completed.sort(key=lambda x: x[0], reverse=True)
                best_seq = completed[0][1]
            else:
                beams.sort(key=lambda x: x[0], reverse=True)
                best_seq = beams[0][1]
            outputs.append(best_seq)
        max_out_len = max(len(o) for o in outputs)
        padded_outputs = [o + [self.tgt_pad_id] * (max_out_len - len(o)) for o in outputs]
        return torch.tensor(padded_outputs, dtype=torch.long, device=src.device)
