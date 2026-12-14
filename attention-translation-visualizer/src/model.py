import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.2)

    def forward(self, tokens):
        embedded = self.dropout(self.embedding(tokens))
        outputs, hidden = self.gru(embedded)
        # hidden: (2, batch, hidden_dim); concatenate final forward/backward states.
        initial_decoder_state = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return outputs, initial_decoder_state


class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_projection = nn.Linear(encoder_dim, attention_dim, bias=False)
        self.decoder_projection = nn.Linear(decoder_dim, attention_dim, bias=False)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, decoder_state, encoder_outputs, source_mask):
        # decoder_state: (batch, decoder_dim); encoder_outputs: (batch, src_len, encoder_dim)
        enc = self.encoder_projection(encoder_outputs)
        dec = self.decoder_projection(decoder_state).unsqueeze(1)
        energies = self.score(torch.tanh(enc + dec)).squeeze(-1)
        energies = energies.masked_fill(~source_mask, -1e9)
        weights = F.softmax(energies, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, encoder_dim, decoder_dim, attention_dim, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)
        self.gru = nn.GRU(embedding_dim + encoder_dim, decoder_dim, batch_first=True)
        self.output = nn.Linear(decoder_dim + encoder_dim + embedding_dim, vocab_size)
        self.dropout = nn.Dropout(0.2)

    def forward_step(self, input_token, hidden, encoder_outputs, source_mask):
        embedded = self.dropout(self.embedding(input_token)).unsqueeze(1)
        context, attention = self.attention(hidden.squeeze(0), encoder_outputs, source_mask)
        gru_input = torch.cat((embedded, context.unsqueeze(1)), dim=-1)
        output, hidden = self.gru(gru_input, hidden)
        logits = self.output(torch.cat((output.squeeze(1), context, embedded.squeeze(1)), dim=-1))
        return logits, hidden, attention


class Seq2SeqAttention(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, embedding_dim=128, hidden_dim=128, pad_idx=0):
        super().__init__()
        encoder_dim = hidden_dim * 2
        decoder_dim = hidden_dim * 2
        self.encoder = Encoder(src_vocab_size, embedding_dim, hidden_dim, pad_idx)
        self.decoder = Decoder(
            tgt_vocab_size, embedding_dim, encoder_dim, decoder_dim,
            attention_dim=hidden_dim * 2, pad_idx=pad_idx
        )
        self.pad_idx = pad_idx

    def forward(self, source, target, teacher_forcing_ratio=0.5):
        batch_size, target_len = target.shape
        encoder_outputs, hidden_state = self.encoder(source)
        source_mask = source.ne(self.pad_idx)
        hidden = hidden_state.unsqueeze(0)
        input_token = target[:, 0]
        logits_steps = []
        attention_steps = []
        for t in range(1, target_len):
            logits, hidden, attention = self.decoder.forward_step(
                input_token, hidden, encoder_outputs, source_mask
            )
            logits_steps.append(logits)
            attention_steps.append(attention)
            use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            input_token = target[:, t] if use_teacher else logits.argmax(dim=-1)
        return torch.stack(logits_steps, dim=1), torch.stack(attention_steps, dim=1)
