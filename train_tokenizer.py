"""One-off script: train the BPE tokenizer on train_corpus.txt and save
merges to bpe_merges.json (loaded automatically by tokenizer.load()).

    python train_tokenizer.py --data ../data/train_corpus.txt --vocab_size 1536
"""
import argparse
import time

import tokenizer as tokenizer_mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab_size", type=int, default=1536)
    ap.add_argument("--out", default="bpe_merges.json")
    args = ap.parse_args()

    text = open(args.data, encoding="utf-8").read()
    t0 = time.time()
    merges = tokenizer_mod.train_bpe(text, args.vocab_size, verbose=True)
    print(f"trained {len(merges)} merges in {time.time()-t0:.1f}s "
          f"(vocab_size={256+len(merges)})")

    tok = tokenizer_mod.BPETokenizer(merges)
    tok.save(args.out)

    # sanity: lossless round trip on a slice of the training text itself
    sample = text[:200000]
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample, "round trip failed on training sample!"
    n_bytes = len(sample.encode("utf-8"))
    print(f"sample round-trip OK: {n_bytes:,} bytes -> {len(ids):,} tokens "
          f"({n_bytes/len(ids):.2f} bytes/token)")


if __name__ == "__main__":
    main()
