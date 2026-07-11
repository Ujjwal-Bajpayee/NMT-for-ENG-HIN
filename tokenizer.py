from pathlib import Path
from typing import List, Union
import sentencepiece as spm

class SentencePieceTokenizer:
    def __init__(self, model_prefix: Union[str, Path]) -> None:
        self.model_path = Path(f"{model_prefix}.model")
        self.vocab_path = Path(f"{model_prefix}.vocab")
        self.sp = spm.SentencePieceProcessor()
        if self.model_path.exists():
            self.sp.load(str(self.model_path))

    @staticmethod
    def train(
        corpus_path: Union[str, Path],
        model_prefix: Union[str, Path],
        vocab_size: int,
    ) -> None:
        model_prefix_path = Path(model_prefix)
        model_prefix_path.parent.mkdir(parents=True, exist_ok=True)
        spm.SentencePieceTrainer.train(
            input=str(corpus_path),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            character_coverage=0.9995,
            model_type="bpe",
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="<pad>",
            unk_piece="<unk>",
            bos_piece="<s>",
            eos_piece="</s>",
            split_by_unicode_script=True,
            byte_fallback=True,
        )

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.sp.load(str(self.model_path))

    @property
    def pad_id(self) -> int:
        return self.sp.pad_id()

    @property
    def unk_id(self) -> int:
        return self.sp.unk_id()

    @property
    def bos_id(self) -> int:
        return self.sp.bos_id()

    @property
    def eos_id(self) -> int:
        return self.sp.eos_id()

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        special_ids = {self.pad_id, self.bos_id, self.eos_id}
        filtered_ids = [idx for idx in ids if idx not in special_ids]
        return self.sp.decode(filtered_ids)

    def encode_batch(self, texts: List[str], add_special_tokens: bool = True) -> List[List[int]]:
        return [self.encode(text, add_special_tokens) for text in texts]

    def decode_batch(self, batch_ids: List[List[int]]) -> List[str]:
        return [self.decode(ids) for ids in batch_ids]
