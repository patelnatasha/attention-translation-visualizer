import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.data import (
    TranslationDataset, Vocabulary, collate_batch, load_parallel_corpus,
    save_vocabularies
)
from src.model import Seq2SeqAttention


def run_epoch(model, loader, optimizer, criterion, device, training=True):
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    for source, target in loader:
        source, target = source.to(device), target.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits, _ = model(source, target, teacher_forcing_ratio=0.5 if training else 0.0)
            gold = target[:, 1:]
            loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        count = gold.ne(0).sum().item()
        total_loss += loss.item() * count
        total_tokens += count
    return total_loss / max(total_tokens, 1)


def main():
    parser = argparse.ArgumentParser(description="Train GRU machine translation with Bahdanau attention")
    parser.add_argument("--max-pairs", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--max-vocab", type=int, default=20000)
    parser.add_argument("--max-length", type=int, default=40)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    if args.max_pairs < 10000:
        parser.error("--max-pairs must be at least 10000 to meet the assignment requirement.")

    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading {args.max_pairs:,} English-French parallel sentence pairs...")
    pairs = load_parallel_corpus(args.max_pairs)

    src_vocab = Vocabulary.build([p[0] for p in pairs], args.max_vocab)
    tgt_vocab = Vocabulary.build([p[1] for p in pairs], args.max_vocab)
    dataset = TranslationDataset(pairs, src_vocab, tgt_vocab, args.max_length)

    val_size = max(1, int(len(dataset) * 0.05))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    model = Seq2SeqAttention(
        len(src_vocab.itos), len(tgt_vocab.itos),
        args.embedding_dim, args.hidden_dim
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_vocabularies(src_vocab, tgt_vocab, output_dir / "vocab.json")

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, criterion, device, True)
        val_loss = run_epoch(model, val_loader, optimizer, criterion, device, False)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            checkpoint = {
                "model_state": model.state_dict(),
                "src_vocab_size": len(src_vocab.itos),
                "tgt_vocab_size": len(tgt_vocab.itos),
                "embedding_dim": args.embedding_dim,
                "hidden_dim": args.hidden_dim,
                "max_length": args.max_length,
                "pairs_used": len(pairs),
                "best_val_loss": best_val,
            }
            torch.save(checkpoint, output_dir / "best_model.pt")
            print(f"Saved best checkpoint to {output_dir / 'best_model.pt'}")

    with open(output_dir / "training_info.json", "w", encoding="utf-8") as f:
        json.dump({"pairs_used": len(pairs), "epochs": args.epochs, "best_validation_loss": best_val}, f, indent=2)
    print("Training complete.")


if __name__ == "__main__":
    main()
