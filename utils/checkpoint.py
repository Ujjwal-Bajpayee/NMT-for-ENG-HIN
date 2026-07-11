from pathlib import Path
from typing import Any, Dict
import torch

def save_checkpoint(state: Dict[str, Any], checkpoint_dir: Path, filename: str = "checkpoint.pt") -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / filename
    torch.save(state, checkpoint_path)

def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=device)
