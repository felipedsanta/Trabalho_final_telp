"""Configurações centrais e carregamento de variáveis de ambiente."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Carrega .env caso exista, sem sobrescrever variáveis já definidas no ambiente.
load_dotenv(dotenv_path=ENV_PATH, override=False)

DATA_DIR = BASE_DIR / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_docs"
EVAL_DATASET_PATH = DATA_DIR / "eval_dataset.json"

DEFAULT_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
DEFAULT_JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "gemini-2.5-flash")
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

CHAT_MODEL_OPTIONS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-2.5-pro",
]

EMBEDDING_MODEL_OPTIONS = [
    "gemini-embedding-001",
    "gemini-embedding-2",
    "text-embedding-004",
]

DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 4
DEFAULT_SCORE_THRESHOLD = 0.35
DEFAULT_TEMPERATURE = 0.0

ESTRATEGIA_OPTIONS = [
    "similarity",
    "mmr",
    "similarity_score_threshold",
]

ESTRATEGIA_LABELS = {
    "similarity": "Similarity (similaridade por cosseno)",
    "mmr": "MMR (relevância + diversidade)",
    "similarity_score_threshold": "Threshold (filtro mínimo de relevância)",
}


def obter_google_api_key() -> str:
    """Retorna a GOOGLE_API_KEY configurada no ambiente/.env ou string vazia."""
    return os.getenv("GOOGLE_API_KEY", "").strip()
