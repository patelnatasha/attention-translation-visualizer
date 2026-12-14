import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIALS = [PAD, UNK, BOS, EOS]


def tokenize(text: str):
    text = text.strip().lower()
    return re.findall(r"\w+(?:['’]\w+)?|[^\w\s]", text, flags=re.UNICODE)


class Vocabulary:
    def __init__(self, tokens):
        self.itos = list(tokens)
        self.stoi = {token: i for i, token in enumerate(self.itos)}

    @classmethod
    def build(cls, sentences, max_size=20000, min_freq=2):
        counts = Counter(token for sentence in sentences for token in tokenize(sentence))
        words = [w for w, count in counts.most_common() if count >= min_freq and w not in SPECIALS]
        return cls(SPECIALS + words[: max(0, max_size - len(SPECIALS))])

    def encode(self, sentence, max_length=40):
        tokens = tokenize(sentence)[: max_length - 2]
        ids = [self.stoi[BOS]]
        ids.extend(self.stoi.get(token, self.stoi[UNK]) for token in tokens)
        ids.append(self.stoi[EOS])
        return ids

    def decode(self, ids):
        tokens = []
        for idx in ids:
            token = self.itos[int(idx)]
            if token == EOS:
                break
            if token not in SPECIALS:
                tokens.append(token)
        return tokens

    def to_dict(self):
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data):
        return cls(data["itos"])


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_length=40):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        src, tgt = self.pairs[index]
        return (
            torch.tensor(self.src_vocab.encode(src, self.max_length), dtype=torch.long),
            torch.tensor(self.tgt_vocab.encode(tgt, self.max_length), dtype=torch.long),
        )


def collate_batch(batch):
    src, tgt = zip(*batch)
    src_pad = pad_sequence(src, batch_first=True, padding_value=0)
    tgt_pad = pad_sequence(tgt, batch_first=True, padding_value=0)
    return src_pad, tgt_pad


def load_parallel_corpus(max_pairs=10000):
    if max_pairs < 10000:
        raise ValueError("The assignment requires at least 10,000 parallel sentence pairs.")
    dataset = load_dataset("opus100", "en-fr", split="train")
    pairs = []
    for row in dataset:
        translation = row.get("translation", {})
        en, fr = translation.get("en"), translation.get("fr")
        if en and fr:
            en, fr = en.strip(), fr.strip()
            if en and fr:
                pairs.append((en, fr))
        if len(pairs) >= max_pairs:
            break
    if len(pairs) < 10000:
        raise RuntimeError(f"Only found {len(pairs)} usable pairs; at least 10,000 are required.")
    return pairs


def save_vocabularies(src_vocab, tgt_vocab, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"src": src_vocab.to_dict(), "tgt": tgt_vocab.to_dict()}, f, ensure_ascii=False)


def load_vocabularies(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Vocabulary.from_dict(data["src"]), Vocabulary.from_dict(data["tgt"])
