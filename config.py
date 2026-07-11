from dataclasses import dataclass
from pathlib import Path
import torch

@dataclass(frozen=True)
class Config:
    src_lang: str = "en"
    tgt_lang: str = "hi"
    dataset_name: str = "cfilt/iitb-english-hindi"
    workspace_dir: Path = Path(__file__).parent.resolve()
    data_dir: Path = Path(__file__).parent.resolve() / "data"
    checkpoint_dir: Path = Path(__file__).parent.resolve() / "checkpoints"
    src_vocab_size: int = 32000
    tgt_vocab_size: int = 32000
    d_model: int = 512
    nhead: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 128
    batch_size: int = 32
    accumulate_grad_batches: int = 4
    epochs: int = 20
    learning_rate: float = 2e-4
    warmup_steps: int = 781
    label_smoothing: float = 0.1
    clip_grad: float = 1.0
    seed: int = 42
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision: bool = torch.cuda.is_available()

    def __post_init__(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @property
    def src_tokenizer_path(self) -> Path:
        return self.data_dir / f"tokenizer_{self.src_lang}"

    @property
    def tgt_tokenizer_path(self) -> Path:
        return self.data_dir / f"tokenizer_{self.tgt_lang}"
