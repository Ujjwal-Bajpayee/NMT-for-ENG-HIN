import json
from pathlib import Path
from typing import List, Dict, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizer import SentencePieceTokenizer

class NMTDataset(Dataset):
    def __init__(self, file_path: Path, src_tokenizer: SentencePieceTokenizer, tgt_tokenizer: SentencePieceTokenizer, max_seq_len: int) -> None:
        self.data: List[Dict[str, str]] = []
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                self.data.append(json.loads(line))
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        item = self.data[idx]
        src_ids = self.src_tokenizer.encode(item["en"], add_special_tokens=True)
        tgt_ids = self.tgt_tokenizer.encode(item["hi"], add_special_tokens=True)
        if len(src_ids) > self.max_seq_len:
            src_ids = src_ids[:self.max_seq_len - 1] + [self.src_tokenizer.eos_id]
        if len(tgt_ids) > self.max_seq_len:
            tgt_ids = tgt_ids[:self.max_seq_len - 1] + [self.tgt_tokenizer.eos_id]
        return {"src_ids": src_ids, "tgt_ids": tgt_ids}

class NMTCollate:
    def __init__(self, src_pad_id: int, tgt_pad_id: int) -> None:
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id

    def __call__(self, batch: List[Dict[str, List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src_list = [item["src_ids"] for item in batch]
        tgt_list = [item["tgt_ids"] for item in batch]
        max_src_len = max(len(s) for s in src_list)
        max_tgt_len = max(len(t) for t in tgt_list)
        padded_src = []
        padded_tgt_input = []
        padded_tgt_label = []
        for src_ids in src_list:
            pad_len = max_src_len - len(src_ids)
            padded_src.append(src_ids + [self.src_pad_id] * pad_len)
        for tgt_ids in tgt_list:
            tgt_input = tgt_ids[:-1]
            tgt_label = tgt_ids[1:]
            max_len = max_tgt_len - 1
            pad_len_input = max_len - len(tgt_input)
            pad_len_label = max_len - len(tgt_label)
            padded_tgt_input.append(tgt_input + [self.tgt_pad_id] * pad_len_input)
            padded_tgt_label.append(tgt_label + [self.tgt_pad_id] * pad_len_label)
        return (
            torch.tensor(padded_src, dtype=torch.long),
            torch.tensor(padded_tgt_input, dtype=torch.long),
            torch.tensor(padded_tgt_label, dtype=torch.long)
        )

def get_dataloader(
    file_path: Path,
    src_tokenizer: SentencePieceTokenizer,
    tgt_tokenizer: SentencePieceTokenizer,
    max_seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    dataset = NMTDataset(file_path, src_tokenizer, tgt_tokenizer, max_seq_len)
    collate_fn = NMTCollate(src_tokenizer.pad_id, tgt_tokenizer.pad_id)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )
