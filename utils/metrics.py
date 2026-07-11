import math
from typing import List, Dict
import numpy as np
import sacrebleu
from rouge_score import rouge_scorer

import re

class HindiTokenizer:
    def tokenize(self, text: str) -> List[str]:
        text = text.lower()
        return re.findall(r"[\w\u0900-\u097f]+", text)

def compute_bleu(predictions: List[str], references: List[str]) -> float:
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return float(bleu.score)

def compute_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False, tokenizer=HindiTokenizer())
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)
        scores["rouge1"].append(score["rouge1"].fmeasure)
        scores["rouge2"].append(score["rouge2"].fmeasure)
        scores["rougeL"].append(score["rougeL"].fmeasure)
    return {key: float(np.mean(val)) for key, val in scores.items()}

def compute_perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")
