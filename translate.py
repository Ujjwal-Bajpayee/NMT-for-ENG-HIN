import sys
import torch
from config import Config
from tokenizer import SentencePieceTokenizer
from model import Transformer
from utils.masks import create_padding_mask

def translate_sentence(model, sentence, src_tokenizer, tgt_tokenizer, config):
    model.eval()
    src_tokens = torch.tensor([src_tokenizer.encode(sentence, add_special_tokens=True)], device=config.device)
    src_mask = (src_tokens == src_tokenizer.pad_id).unsqueeze(1).unsqueeze(2)
    
    with torch.no_grad():
        generated_ids = model.beam_search(
            src_tokens,
            src_mask,
            max_len=config.max_seq_len,
            bos_id=tgt_tokenizer.bos_id,
            eos_id=tgt_tokenizer.eos_id,
            beam_size=4,
            repetition_penalty=1.5
        )
    return tgt_tokenizer.decode(generated_ids[0].tolist())

def main():
    config = Config()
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
    
    checkpoint_path = config.checkpoint_dir / "best_model.pt"
    if not checkpoint_path.exists():
        checkpoint_path = config.checkpoint_dir / "checkpoint.pt"
        
    print(f"Loading model checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    print("\nEnglish to Hindi Translator Ready!")
    print("Type 'exit' or 'quit' to end.\n")
    while True:
        try:
            sentence = input("English: ").strip()
            if not sentence:
                continue
            if sentence.lower() in {"exit", "quit"}:
                break
            translation = translate_sentence(model, sentence, src_tokenizer, tgt_tokenizer, config)
            print(f"Hindi:   {translation}\n")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print("Error during translation:", e)

if __name__ == "__main__":
    main()
