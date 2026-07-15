# NOTES — best configuration

1. **Tokenizer:** from-scratch byte-level BPE, vocab 1536, trained only on `train_corpus.txt`; ids 0–255 stay raw bytes so decoding is a lossless byte round-trip for any UTF-8 (verified on Hindi, Japanese, emoji, control chars).
2. This matters because Devanagari is ~33% of the corpus *bytes* but only ~14% of characters, so a byte tokenizer burns 3× the context on Hindi; BPE gets 2.90 bytes/token, giving the model more real context and bigger predictive units.
3. **Architecture:** the starter GPT (pre-norm, causal self-attention + GELU MLP), n_layer 4, n_head 4, n_embd 160, **block_size 256**, with **weight tying** (input embedding == output head) and GPT-2-style scaled init (residual projections scaled by 1/√(2·n_layer)).
4. Weight tying reclaims the ~256×160 head params the untied baseline wasted, letting the whole model stay at ~1.52M params — well under the 2M cap — while the extra context (256) exploits the shorter BPE sequences almost for free.
5. **Optimiser:** AdamW (β=0.9/0.95), peak lr 6e-4 with 100-step linear warmup then cosine decay to 10%, weight_decay 0.1 (decoupled, excluded from biases/LayerNorm/embeddings), gradient clipping at 1.0.
6. Warmup stabilises the noisy first steps so the higher peak LR is safe, and cosine annealing lets the model settle into a sharper minimum within the fixed 2000-step budget instead of jittering at constant LR.
7. Together these are three *independent, individually-validated* wins — tokenizer (−0.23 bpb), longer context (−0.03), and proper optimisation — each isolated by an A/B on the official scorer.
8. Net effect on dev: baseline byte model **2.3718 bpb → final 2.0885 bpb** (−0.2833, ~12% relative), with the tokenizer accounting for the majority of the gain.
9. Everything is pure PyTorch + numpy + stdlib, CPU-only, no pretrained weights, and `evaluate.py`'s interface is unchanged.
10. The single highest-leverage decision was fixing the tokenizer, because bpb is measured per byte, so shrinking tokens-per-byte is the only lever that improves the metric's *denominator* rather than just fitting the byte stream harder.
