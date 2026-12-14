# Attention Visualizer for Machine Translation

A complete educational English-to-French neural machine translation project using a **GRU encoder-decoder with Bahdanau additive attention**. It trains on at least 10,000 parallel sentence pairs from the Hugging Face `opus100` English-French corpus, serves translations and token-level attention weights through FastAPI, and displays those weights as an interactive Streamlit heatmap.

> This is an educational demonstration, not a production-grade translation service. Attention weights are useful alignment clues, but they are not a complete explanation of a model's reasoning.

## Features

- Recurrent sequence-to-sequence model (bidirectional GRU encoder + GRU decoder).
- Bahdanau attention calculated at every generated target token.
- Training pipeline with a minimum 10,000-pair corpus requirement, validation split, gradient clipping, and checkpoint saving.
- FastAPI endpoint returns translation tokens and attention matrix.
- Streamlit interface with source sentence input, translation output, and Plotly heatmap.
- Docker Compose setup for running the API and UI together.
- CPU-friendly defaults; CUDA is used automatically when available.

## Architecture

```text
English source tokens
        |
Embedding
        |
Bidirectional GRU encoder ---- encoder states ------------------+
        |                                                        |
Initial decoder state                                            |
        |                                                        v
French previous token --> Decoder GRU --> Bahdanau Attention --> Context
                                         |                       |
                                         +------ weighted -------+
                                                encoder states
                                                        |
                                             vocabulary projection
                                                        |
                                             next French token
```

This implementation has one attention mechanism (not multiple transformer heads), so the UI exposes the attention layer rather than a head selector.

## Project structure

```text
attention-translation-visualizer/
├── src/
│   ├── model.py          # Encoder, Bahdanau attention, decoder, seq2seq model
│   ├── data.py           # Tokenization, vocabulary, OPUS-100 loading and batching
│   ├── train.py          # Training and validation loop
│   ├── api.py            # FastAPI translation service
│   └── inference.py      # Checkpoint loading and greedy decoding
├── ui.py                 # Streamlit heatmap dashboard
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── README.md
```

## 1. Requirements

- Python 3.10 or 3.11 recommended
- 8 GB RAM recommended for comfortable dataset preprocessing
- Internet connection for the first dataset download
- GPU optional; training also runs on CPU, but can take significantly longer

## 2. Install locally (Windows PowerShell)

Open PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Train the model

The default command loads 10,000 English-French sentence pairs, trains the model, and saves the checkpoint in `artifacts/`.

```powershell
python -m src.train --max-pairs 10000 --epochs 10
```

For a larger experiment:

```powershell
python -m src.train --max-pairs 30000 --epochs 15
```

Useful options:

```text
--max-pairs       Number of parallel sentence pairs to use (minimum 10000)
--epochs          Training epochs (default 10)
--batch-size      Batch size (default 64)
--embedding-dim   Token embedding size (default 128)
--hidden-dim      GRU hidden size per direction (default 128)
--max-vocab       Maximum vocabulary size per language (default 20000)
--max-length      Maximum tokens per sentence (default 40)
--output-dir      Checkpoint directory (default artifacts)
```

The first run downloads and caches OPUS-100. Training time depends heavily on CPU/GPU, sentence lengths, and settings. Do not close the terminal before training finishes.

Expected files after training:

```text
artifacts/
├── best_model.pt
└── vocab.json
```

The training script refuses fewer than 10,000 sentence pairs to satisfy the assignment's corpus-size requirement. The validation split is taken from the selected parallel corpus.

## 4. Run the API

In PowerShell terminal 1:

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

Check the service:

- Health: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

## 5. Run the web visualizer

In PowerShell terminal 2, activate the same virtual environment and run:

```powershell
streamlit run ui.py
```

Open the local URL printed by Streamlit, usually http://localhost:8501.

Enter an English sentence such as:

```text
The weather is beautiful today.
```

Click **Translate and visualize attention**. The dashboard displays the French output and a heatmap where rows are generated French tokens and columns are English source tokens. Darker/brighter cells indicate larger attention weights (depending on the Plotly theme). Hover over a cell to inspect its numeric weight.

## 6. API example

```powershell
curl.exe -X POST http://127.0.0.1:8000/translate `
  -H "Content-Type: application/json" `
  -d "{\"text\":\"The weather is beautiful today.\"}"
```

Example response shape:

```json
{
  "source_tokens": ["The", "weather", "is", "beautiful", "today", "."],
  "target_tokens": ["Le", "temps", "est", "beau", "aujourd'hui", "."],
  "translation": "Le temps est beau aujourd'hui .",
  "attention": [[0.12, 0.51, 0.08, 0.04, 0.19, 0.06]],
  "attention_layer": "bahdanau"
}
```

The numbers above illustrate the response format only; actual outputs and weights depend on the trained checkpoint.

## 7. Run with Docker

Train the checkpoint locally first (Docker training is intentionally separate because the corpus download and training can take a long time):

```powershell
python -m src.train --max-pairs 10000 --epochs 10
docker compose up --build
```

Then open:

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs

The `artifacts/` directory is mounted into both containers.

## 8. Public hosting

You can deploy the API and UI as separate services on a cloud platform that supports Docker (for example, Render, Railway, or a VM):

1. Train the model and ensure `artifacts/best_model.pt` and `artifacts/vocab.json` exist.
2. Deploy the API using the included `Dockerfile` with start command:
   `uvicorn src.api:app --host 0.0.0.0 --port $PORT`
3. Set `API_URL` in the UI service to the public API URL, e.g. `https://your-api.example.com`.
4. Deploy the UI using the same Docker image with start command:
   `streamlit run ui.py --server.address 0.0.0.0 --server.port $PORT`
5. Ensure the trained `artifacts/` files are included in the deployment or attached as persistent storage.
6. Restrict CORS to your UI domain before production use and add authentication/rate limiting if publicly exposed.

A public URL cannot be created from this source package alone; it requires your hosting account and deployment. The included Docker setup is ready for local testing and cloud deployment.

## Troubleshooting

- **`Model checkpoint not found`**: run the training command first and confirm `artifacts/best_model.pt` and `artifacts/vocab.json` exist.
- **Dataset download error**: check internet access, retry, or consult Hugging Face dataset availability.
- **Out of memory**: lower `--batch-size` to 16 or 32, `--max-length` to 30, or `--max-vocab` to 12000.
- **Slow CPU training**: use a smaller batch or fewer epochs for a smoke test, but keep at least 10,000 training pairs for assignment compliance.
- **Poor translations**: this is a compact model trained on a limited subset; increase data and epochs for better results.

## Evaluation checklist

- [x] Recurrent encoder-decoder architecture
- [x] Bahdanau attention and per-output-token attention weights
- [x] Dataset loader configured for 10,000+ parallel sentence pairs
- [x] Interactive web heatmap
- [x] Lightweight inference API
- [x] Docker packaging and deployment instructions
- [ ] Train on your machine and capture actual loss/translation screenshots
- [ ] Deploy to a public hosting provider and add your live URL to the submission
