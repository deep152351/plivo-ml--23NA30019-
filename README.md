# Plivo 2,000-Step LLM Speedrun

A ~1.5M-parameter GPT trained from scratch on a mixed **English + Hindi** corpus, under hard caps: **≤ 2000 optimizer steps**, **≤ 2,000,000 parameters**, CPU-only, pure PyTorch + numpy + stdlib, no pretrained weights. Scored by **bits-per-byte (bpb)** on held-out text — lower is better.

## Result

| Stage | Change | dev bpb |
|---|---|--:|
| Baseline (starter) | byte tokenizer (vocab 256), block 128, constant-LR Adam | 2.3718 |
| + BPE tokenizer | byte-level BPE, vocab 1536, weight tying, GPT-2 init | 2.1453 |
| + Longer context | `block_size` 128 → 256 | 2.1113 |
| **Final (`ckpt.pt`)** | AdamW + warmup→cosine decay + weight decay + grad clip | **2.0885** |

**Net improvement: 2.3718 → 2.0885 bpb (−0.2833, ~12% relative).** Final model: **1,524,160 params**, **2000 steps**.

## What made the difference

1. **Tokenizer (the biggest lever).** The corpus is ~33% Devanagari *by byte* but only ~14% by character, because UTF-8 stores each Devanagari codepoint as 3 bytes. The byte tokenizer therefore spends 3 tokens per Hindi character and starves the model of context. A from-scratch **byte-level BPE** (vocab 1536, trained only on `train_corpus.txt`) reaches **2.90 bytes/token** and is a **lossless byte round-trip on arbitrary UTF-8** (ids 0–255 remain raw bytes as a fallback). Because bpb is measured per *byte*, this is the only change that improves the metric's denominator rather than just fitting the byte stream harder.
2. **Longer context** is nearly free once sequences are shorter, so `block_size` went 128 → 256.
3. **Proper optimisation:** AdamW (β 0.9/0.95), peak LR 6e-4 with 100-step linear warmup → cosine decay to 10%, decoupled weight decay 0.1 (off for biases/norms/embeddings), gradient clipping at 1.0. Also: input/output **weight tying** and GPT-2-style scaled init.

See **`RUNLOG.md`** for the full per-run hypothesis/change/before-after/conclusion log, **`NOTES.md`** for the best-config summary, and **`SUMMARY.html`** for the visual write-up.

## Files

```
model.py            small GPT (pre-norm attention + GELU MLP), weight tying, GPT-2 init
tokenizer.py        byte-level BPE with lossless byte fallback; load() takes no args
train_tokenizer.py  trains the BPE merges on train_corpus.txt -> bpe_merges.json
train.py            AdamW + warmup/cosine schedule + weight decay + grad clip trainer
evaluate.py         official scorer (bits-per-byte); interface unchanged from starter
bpe_merges.json     saved BPE merge table (loaded automatically by tokenizer.load())
ckpt.pt             final checkpoint (records step count = 2000)
```

> The training data (`train_corpus.txt`) and dev set (`dev_eval.txt`) are the
> provided handout files and are **not** committed here — place them in a
> `data/` folder next to these files to reproduce. Grading uses its own hidden
> text file, so no data is needed to score the checkpoint.

## Run it

The scorer — the exact command used for grading — works in this folder unmodified against any UTF-8 text file:

```bash
python evaluate.py --checkpoint ckpt.pt --text_file <any_text_file>
# on the provided dev set -> {"bpb": 2.0885, "n_params": 1524160, "steps": 2000, ...}
```

Reproduce the full pipeline from scratch (with the handout data placed in `data/`):

```bash
python train_tokenizer.py --data data/train_corpus.txt --vocab_size 1536
python train.py --data data/train_corpus.txt --steps 2000 --out ckpt.pt \
    --n_layer 4 --n_head 4 --n_embd 160 --block_size 256 --batch 8 \
    --lr 6e-4 --lr_schedule cosine --warmup 100 --weight_decay 0.1 --grad_clip 1.0
python evaluate.py --checkpoint ckpt.pt --text_file data/dev_eval.txt
```

Requires only PyTorch (CPU) + numpy + the Python standard library.

## Constraints honored

- ≤ 2000 optimizer steps ✓ (exactly 2000, recorded in `ckpt.pt`)
- ≤ 2,000,000 parameters ✓ (1,524,160)
- Trained only on `data/train_corpus.txt` (tokenizer too) ✓
- Pure PyTorch + numpy + stdlib, CPU-only, no pretrained weights ✓
- `tokenizer.load()` encodes arbitrary UTF-8 with a lossless byte fallback ✓
- `evaluate.py` interface unchanged ✓
