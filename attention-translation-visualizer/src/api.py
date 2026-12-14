from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference import Translator

app = FastAPI(
    title="Attention Translation API",
    description="English-to-French GRU translation with token-level Bahdanau attention.",
    version="1.0.0",
)

# For a public deployment, replace "*" with the exact frontend origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    max_output_length: int = Field(default=40, ge=1, le=80)


@lru_cache(maxsize=1)
def get_translator():
    return Translator()


@app.get("/health")
def health():
    return {"status": "ok", "model": "GRU + Bahdanau attention"}


@app.post("/translate")
def translate(request: TranslationRequest):
    try:
        return get_translator().translate(request.text, request.max_output_length)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}")
