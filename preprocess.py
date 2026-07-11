import json
import unicodedata
from pathlib import Path
from datasets import load_dataset
from config import Config
from tokenizer import SentencePieceTokenizer

def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.strip().split())

def is_purely_clean(en: str, hi: str) -> bool:
    en_words = en.split()
    hi_words = hi.split()
    
    # 1. Length constraints (include short and long sentences)
    if not (2 <= len(en_words) <= 50):
        return False
    if not (2 <= len(hi_words) <= 50):
        return False
        
    # 2. Balanced length ratio
    ratio = len(en_words) / len(hi_words)
    if not (0.4 <= ratio <= 2.5):
        return False
        
    # 3. Filter out code placeholders and HTML/XML tags
    placeholders = ["%s", "%d", "%f", "{", "}", "[", "]", "<", ">", "\\", "do not translate", "dont translate"]
    for ph in placeholders:
        if ph in en or ph in hi:
            return False
            
    # 4. Filter out raw URLs
    if "http" in en or "www" in en:
        return False
        
    # 5. Hindi sentence must contain some Devanagari text (at least 30% of its letters)
    devanagari_count = sum(1 for c in hi if '\u0900' <= c <= '\u097f')
    total_letters = sum(1 for c in hi if c.isalpha())
    if total_letters > 0:
        if (devanagari_count / total_letters) < 0.3:
            return False
    return True

def preprocess_and_save() -> None:
    config = Config()
    dataset = load_dataset(config.dataset_name)
    train_data = dataset["train"].shuffle(seed=config.seed)
    val_data = dataset["validation"]
    train_en_path = config.data_dir / "train_en.txt"
    train_hi_path = config.data_dir / "train_hi.txt"
    train_clean = []
    val_clean = []
    for item in train_data:
        translation = item["translation"]
        en_text = normalize_text(translation.get("en", ""))
        hi_text = normalize_text(translation.get("hi", ""))
        if en_text and hi_text:
            if is_purely_clean(en_text, hi_text):
                train_clean.append({"en": en_text, "hi": hi_text})
                if len(train_clean) >= 100000:
                    break
    for item in val_data:
        translation = item["translation"]
        en_text = normalize_text(translation.get("en", ""))
        hi_text = normalize_text(translation.get("hi", ""))
        if en_text and hi_text:
            if is_purely_clean(en_text, hi_text):
                val_clean.append({"en": en_text, "hi": hi_text})
    with open(train_en_path, "w", encoding="utf-8") as file_en, open(train_hi_path, "w", encoding="utf-8") as file_hi:
        for item in train_clean:
            file_en.write(item["en"] + "\n")
            file_hi.write(item["hi"] + "\n")
    train_jsonl_path = config.data_dir / "train.jsonl"
    val_jsonl_path = config.data_dir / "val.jsonl"
    with open(train_jsonl_path, "w", encoding="utf-8") as file:
        for item in train_clean:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(val_jsonl_path, "w", encoding="utf-8") as file:
        for item in val_clean:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    SentencePieceTokenizer.train(train_en_path, config.src_tokenizer_path, config.src_vocab_size)
    SentencePieceTokenizer.train(train_hi_path, config.tgt_tokenizer_path, config.tgt_vocab_size)

if __name__ == "__main__":
    preprocess_and_save()
