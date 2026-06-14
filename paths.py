"""Shared project paths and environment configuration."""
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PDFS_DIR = DATA_DIR / "pdfs"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
ASSETS_DIR = PROJECT_ROOT / "assets"
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_PDF_PATH = PDFS_DIR / "YOLO.pdf"
DEFAULT_PDF_NAME = "YOLO"

load_dotenv(ENV_FILE)
