"""Configuration settings for the Personalized Study and Quiz Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"
INDEX_DIR = PROJECT_ROOT / "data" / "index"
EXPORTS_DIR = PROJECT_ROOT / "exports"

INDEX_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class AppConfig:
    """Runtime configuration for LLM providers, RAG thresholds, and agent limits."""

    llm_provider: str = os.getenv("LLM_PROVIDER", "offline").strip().lower()
    gemini_api_key: str = os.getenv("GOOGLE_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2").strip()

    # RAG retrieval & verification thresholds
    chunk_size: int = 680
    chunk_overlap: int = 110
    top_k: int = 6
    min_evidence_score: float = 0.14
    min_grounding_overlap: float = 0.22
    max_revisions: int = 2
