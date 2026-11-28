from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data" / "papers"
INDEX_DIR = PROJECT_DIR / "vector_store"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"