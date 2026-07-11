# Neural Machine Translation (English to Hindi)


An optimized, high-fidelity **Transformer Sequence-to-Sequence** model built entirely from scratch in PyTorch to translate natural English sentences into fluent Hindi.

---

## System Architecture

The model implements the classic encoder-decoder Transformer structure. Below is the data flow and layer architecture of our implementation:

```mermaid
graph TD
    %% Source Input Flow
    src_input[English Source Input] --> src_tok[SentencePiece English Tokenizer]
    src_tok --> src_emb[Source Word Embeddings]
    src_emb --> src_pe[Positional Encoding]
    src_pe --> enc_stack[Encoder Stack x4 Layers]
    
    %% Encoder Layer Details
    subgraph Encoder Layer
        enc_stack --> enc_sa[Multi-Head Self-Attention]
        enc_sa --> enc_norm1[Add & LayerNorm]
        enc_norm1 --> enc_ff[Position-Wise FeedForward]
        enc_ff --> enc_norm2[Add & LayerNorm]
    end
    
    %% Target Input Flow
    tgt_input[Hindi Target Input] --> tgt_tok[SentencePiece Hindi Tokenizer]
    tgt_tok --> tgt_emb[Target Word Embeddings]
    tgt_emb --> tgt_pe[Positional Encoding]
    tgt_pe --> dec_stack[Decoder Stack x4 Layers]
    
    %% Decoder Layer Details
    subgraph Decoder Layer
        dec_stack --> dec_sa[Causal Multi-Head Self-Attention]
        dec_sa --> dec_norm1[Add & LayerNorm]
        dec_norm1 --> dec_ca[Multi-Head Cross-Attention]
        enc_norm2 -->|Encoder Keys & Values| dec_ca
        dec_ca --> dec_norm2[Add & LayerNorm]
        dec_norm2 --> dec_ff[Position-Wise FeedForward]
        dec_ff --> dec_norm3[Add & LayerNorm]
    end
    
    %% Output Generation
    dec_norm3 --> gen_proj[Linear Projection]
    gen_proj --> out_tokens[Output Hindi Tokens]
```

### Key Modules Built from Scratch:
1. **MultiHeadAttention**: Handles keys, queries, and values splitting with vectorized scaled dot-product attention and mask masking.
2. **Causal Masking & Padding Masking**: Handles masking for target sequences (so tokens cannot look ahead to future steps) and padding sequences for source inputs.
3. **LayerNorm**: Custom layer normalization (stabilized in FP32) to prevent gradients collapsing during mixed-precision training.

---

## Performance & Final Metrics (Epoch 20)

| Evaluation Metric | Value | Meaning |
| :--- | :--- | :--- |
| **ROUGE-L** | `0.2757` (27.57%) | Strong word and phrase-level overlap |
| **BLEU** | `5.33` | Significant n-gram alignment on custom vocabulary |
| **Perplexity (PPL)** | `277.53` | Low uncertainty in target word selection |

---

## Translation Showcases

Below are direct model outputs after 20 epochs of training compared against human reference translations:

| English Source | Model Translation (Hindi) 
| :--- | :--- 
| `he works in a bank` | **वह बैंक में काम करता है** 
| `what are you doing` | **क्या कर रहे हैं** 
| `Ramesh Saatpute examined the fort.` | **रमेश चन्द्र ने किले की जांच की।** 
| `Komal had married only two months ago.` | **कुल मिलाकर केवल दो महीने का विवाह हुआ था।**

---

## Data Pipeline & Optimization Features

* **32,000 Vocab & Byte Fallback**: Resolves Out-of-Vocabulary (OOV) names (like proper nouns) by decomposing unseen characters to raw UTF-8 bytes under the hood, completely preventing `<unk>` errors.
* **Relaxed Filtering (100k Clean Dataset)**: Rebuilt the IITB corpus subset to retain conversational features, digits, short sentences (basic syntax), and loanwords (e.g. `computer`, `bank`).
* **Gradient Accumulation**: Aggregates gradients over `4` batches (of size 32) to simulate a stable effective batch size of `128` (improving model convergence).
* **Warmup & Cosine Annealing Scheduler**: Linearly warms up the learning rate to `2e-4` in the first epoch, followed by a cosine decay to ensure smooth optimization.
* **Repetition-Penalized Beam Search**: The inference decoder applies a penalty (`1.5`) to previously generated tokens, preventing repetition loops (e.g., `पी. पी. पी.`) on long inputs.

---

## Running the Translator

### 1. Enable UTF-8 Console Rendering (Windows)
To print Devanagari script characters correctly without crashes or garbage output in Windows Command Prompt or PowerShell, run:
```powershell
chcp 65001
```

### 2. Launch the Interface
Start the interactive translator script:
```bash
python translate.py
```

*Example Output:*
```text
Loading model checkpoint from checkpoints/best_model.pt...
English to Hindi Translator Ready!

English: he works in a bank
Hindi:   वह बैंक में काम करता है
```

### 3. Pipeline Scripts
* `preprocess.py`: Processes the HuggingFace IITB dataset and trains BPE models.
* `train.py`: Launches the training loop with Cosine Warmup scheduling and gradient accumulation.
* `model/transformer.py`: Contains custom Transformer implementations.
