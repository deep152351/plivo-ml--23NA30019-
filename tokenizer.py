"""Byte-level BPE tokenizer trained only on train_corpus.txt.

Why: the baseline byte tokenizer spends 3 tokens on every Devanagari
character (UTF-8 encodes U+0900-U+097F as 3 bytes), so ~33% of this
corpus's bytes (Hindi text, ~14% of characters) burn 3x the sequence
length and 3x the context-window budget that Latin text does. A small
learned BPE vocabulary merges the common byte n-grams -- most
frequently whole Devanagari characters and common syllable/word pieces
in both scripts -- back down towards ~1 token each, which both shortens
sequences (more real context per block_size) and gives the model
semantically bigger units.

Guarantees kept:
  * encode/decode is a lossless byte round trip for ANY UTF-8 text.
    The base vocabulary (ids 0-255) is exactly the raw bytes, so any
    input that contains sequences the merges never learned still falls
    back to raw bytes -- nothing is ever unrepresentable.
  * load() takes no required args and resolves its saved merge table
    relative to this file, so it works regardless of cwd.
  * interface: load() -> object with .encode(str)->list[int],
    .decode(list[int])->str, .vocab_size.
"""
import json
import os
import re
from collections import Counter

_MERGES_FILENAME = "bpe_merges.json"

# GPT-2 style pre-tokenizer, generalized with \w (Unicode-aware in
# Python's re by default, so it covers Devanagari the same as Latin).
# The trailing "|." catch-all guarantees every character lands in some
# chunk even if none of the earlier branches match it (e.g. rare
# symbols, control chars) -- this is what keeps encode() total over
# arbitrary UTF-8 input.
_SPLIT_RE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+|.",
    re.DOTALL,
)


def _chunks(text):
    return _SPLIT_RE.findall(text)


def _get_pair_counts(chunk_freqs, pair_count, pair_to_chunks):
    for chunk, freq in chunk_freqs.items():
        for a, b in zip(chunk, chunk[1:]):
            pair_count[(a, b)] += freq
            pair_to_chunks[(a, b)].add(chunk)


def train_bpe(text, vocab_size, verbose=False):
    """Train byte-level BPE merges on `text`. Returns list of merge
    pairs in learned order, e.g. [[104, 101], ...] meaning byte-ids
    104,101 were merged into new id 256 (first merge), etc."""
    assert vocab_size >= 256
    num_merges = vocab_size - 256

    raw_chunks = _chunks(text)
    chunk_freqs = Counter(tuple(c.encode("utf-8")) for c in raw_chunks)

    pair_count = Counter()
    pair_to_chunks = {}
    for chunk, freq in chunk_freqs.items():
        for a, b in zip(chunk, chunk[1:]):
            pair_count[(a, b)] += freq
            pair_to_chunks.setdefault((a, b), set()).add(chunk)

    merges = []
    next_id = 256
    for i in range(num_merges):
        if not pair_count:
            break
        pair = max(pair_count, key=lambda p: (pair_count[p], p))
        if pair_count[pair] < 2:
            break
        affected = pair_to_chunks.get(pair, set())
        for chunk in list(affected):
            freq = chunk_freqs.pop(chunk, None)
            if freq is None:
                continue
            for a, b in zip(chunk, chunk[1:]):
                pair_count[(a, b)] -= freq
                if pair_count[(a, b)] <= 0:
                    pair_count.pop((a, b), None)

            new_chunk = []
            j = 0
            while j < len(chunk):
                if j < len(chunk) - 1 and chunk[j] == pair[0] and chunk[j + 1] == pair[1]:
                    new_chunk.append(next_id)
                    j += 2
                else:
                    new_chunk.append(chunk[j])
                    j += 1
            new_chunk = tuple(new_chunk)
            chunk_freqs[new_chunk] = chunk_freqs.get(new_chunk, 0) + freq

            for a, b in zip(new_chunk, new_chunk[1:]):
                pair_count[(a, b)] += freq
                pair_to_chunks.setdefault((a, b), set()).add(new_chunk)

        pair_to_chunks.pop(pair, None)
        merges.append(list(pair))
        if verbose and (i + 1) % 200 == 0:
            print(f"  bpe merge {i+1}/{num_merges}: {pair} -> {next_id}")
        next_id += 1

    return merges


class BPETokenizer:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab_size = 256 + len(self.merges)

        # id -> raw bytes, built up in merge order so every id resolves.
        id_bytes = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            id_bytes[256 + i] = id_bytes[a] + id_bytes[b]
        self._id_bytes = id_bytes

    def _bpe_chunk(self, ids):
        ids = list(ids)
        while len(ids) > 1:
            pairs = list(zip(ids, ids[1:]))
            ranked = [(self.rank[p], idx) for idx, p in enumerate(pairs) if p in self.rank]
            if not ranked:
                break
            _, idx = min(ranked)
            a, b = ids[idx], ids[idx + 1]
            new_id = 256 + self.rank[(a, b)]
            ids = ids[:idx] + [new_id] + ids[idx + 2:]
        return ids

    def encode(self, text):
        out = []
        for chunk in _chunks(text):
            byte_ids = list(chunk.encode("utf-8"))
            out.extend(self._bpe_chunk(byte_ids))
        return out

    def decode(self, ids):
        raw = b"".join(self._id_bytes[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "bpe", "merges": self.merges}, f)


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "byte"}, f)


def load(path=None):
    """Return the tokenizer used by train.py / evaluate.py. Falls back
    to the raw byte tokenizer if no trained merge table is found, so
    this never fails even before train_tokenizer.py has been run."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), _MERGES_FILENAME)
    if not os.path.exists(path):
        return ByteTokenizer()
    with open(path) as f:
        data = json.load(f)
    if data.get("type") != "bpe":
        return ByteTokenizer()
    return BPETokenizer(data["merges"])
