"""Application settings loaded from environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Paths
ML_DATA_DIR = PROJECT_ROOT / "data" / "ml"
RAG_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "rag" / "documents"
CHROMA_DIR = PROJECT_ROOT / "rag" / "chroma_db"
ML_MODELS_DIR = PROJECT_ROOT / "ml" / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Agent
MAX_AGENT_ITERATIONS = 5

# Ollama settings live in config/ollama.py
