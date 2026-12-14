from pathlib import Path

import torch

from src.data import BOS, EOS, Vocabulary, load_vocabularies
from src.model import Seq2SeqAttention


class Translator:
    def __init__(self, artifact_dir="artifacts", device=None):
        self.artifact_dir = Path(artifact_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint_path = self.artifact_dir / "best_model.pt"
        vocab_path = self.artifact_dir / "vocab.json"
        if not checkpoint_path.exists() or not vocab_path.exists():
            raise FileNotFoundError(
                "Model checkpoint not found. Run: python -m src.train --max-pairs 10000"
            )
        self.src_vocab, self.tgt_vocab = load_vocabularies(vocab_path)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.max_length = checkpoint.get("max_length", 40)
        self.model = Seq2SeqAttention(
            checkpoint["src_vocab_size"], checkpoint["tgt_vocab_size"],
            checkpoint["embedding_dim"], checkpoint["hidden_dim"]
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    @torch.inference_mode()
    def translate(self, text, max_output_length=40):
        from src.data import tokenize
        source_tokens = tokenize(text)[: self.max_length - 2]
        if not source_tokens:
            raise ValueError("Please enter a non-empty source sentence.")
        source_ids = self.src_vocab.encode(text, self.max_length)
        source = torch.tensor([source_ids], dtype=torch.long, device=self.device)
        encoder_outputs, initial_state = self.model.encoder(source)
        source_mask = source.ne(0)
        hidden = initial_state.unsqueeze(0)
        current = torch.tensor([self.tgt_vocab.stoi[BOS]], dtype=torch.long, device=self.device)

        output_ids, attention_rows = [], []
        for _ in range(max_output_length):
            logits, hidden, weights = self.model.decoder.forward_step(
                current, hidden, encoder_outputs, source_mask
            )
            next_id = int(logits.argmax(dim=-1).item())
            if next_id == self.tgt_vocab.stoi[EOS]:
                break
            output_ids.append(next_id)
            attention_rows.append(weights.squeeze(0).cpu().tolist())
            current = torch.tensor([next_id], dtype=torch.long, device=self.device)

        target_tokens = self.tgt_vocab.decode(output_ids)
        # Remove source BOS/EOS positions; columns now line up with visible source tokens.
        attention = [row[1:1 + len(source_tokens)] for row in attention_rows]
        return {
            "source_tokens": source_tokens,
            "target_tokens": target_tokens,
            "translation": " ".join(target_tokens),
            "attention": attention,
            "attention_layer": "Bahdanau additive attention",
        }
