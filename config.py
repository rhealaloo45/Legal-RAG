import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Required API Keys
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
# Fail loudly if missing
if not OPENROUTER_API_KEY:
    raise ValueError("CRITICAL: OPENROUTER_API_KEY is not set in the environment variables.")

# NOMIC_API_KEY is required by specification, but we are using local Ollama. 
# We'll check for it, but allow a fallback/dummy if using local Ollama.
NOMIC_API_KEY = os.getenv("NOMIC_API_KEY")
USE_OLLAMA = os.getenv("USE_OLLAMA", "true").lower() == "true"

if not USE_OLLAMA and not NOMIC_API_KEY:
    raise ValueError("CRITICAL: NOMIC_API_KEY is not set, and USE_OLLAMA is false.")

# ChromaDB Configs
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "legal_docs")

# Chunking Configs
CHUNK_SIZE_TOKENS = int(os.getenv("CHUNK_SIZE_TOKENS", 400))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", 60))

# Retrieval Configs
BM25_TOP_K = int(os.getenv("BM25_TOP_K", 20))
VECTOR_TOP_K = int(os.getenv("VECTOR_TOP_K", 20))
RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", 10))
FINAL_CHUNKS = int(os.getenv("FINAL_CHUNKS", 6))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.45))

# LLM Configs
PRIMARY_LLM = os.getenv("PRIMARY_LLM", "meta-llama/llama-3.1-8b-instruct")
FALLBACK_LLM = os.getenv("FALLBACK_LLM", "mistralai/mistral-7b-instruct")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 512))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.0))

# Ollama Configs (for local embedding)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
