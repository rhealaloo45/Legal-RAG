import requests
import config

class OllamaEmbedder:
    def __init__(self):
        self.base_url = config.OLLAMA_BASE_URL.rstrip('/')
        self.model = config.OLLAMA_EMBED_MODEL

    def embed_query(self, text: str) -> list:
        """Embed a search query using the 'search_query: ' prefix."""
        prefixed = f"search_query: {text}"
        return self._embed_single(prefixed)

    def embed_documents(self, texts: list) -> list:
        """Embed a list of documents using the 'search_document: ' prefix."""
        prefixed_texts = [f"search_document: {t}" for t in texts]
        return self._embed_batch(prefixed_texts)

    def _embed_single(self, text: str) -> list:
        try:
            # Attempt to use the modern /api/embed endpoint
            url = f"{self.base_url}/api/embed"
            response = requests.post(url, json={"model": self.model, "input": text}, timeout=30)
            if response.status_code == 200:
                data = response.json()
                if "embeddings" in data and len(data["embeddings"]) > 0:
                    return data["embeddings"][0]

            # Fallback to the legacy /api/embeddings endpoint
            url = f"{self.base_url}/api/embeddings"
            response = requests.post(url, json={"model": self.model, "prompt": text}, timeout=30)
            response.raise_for_status()
            return response.json()["embedding"]
        except Exception as e:
            raise RuntimeError(f"Ollama embedding failed for text: {str(e)}")

    def _embed_batch(self, texts: list) -> list:
        if not texts:
            return []
        try:
            # Try batch embedding using modern /api/embed
            url = f"{self.base_url}/api/embed"
            response = requests.post(url, json={"model": self.model, "input": texts}, timeout=60)
            if response.status_code == 200:
                data = response.json()
                if "embeddings" in data:
                    return data["embeddings"]

            # Fallback: process one by one
            return [self._embed_single(t) for t in texts]
        except Exception:
            # Handle failure by executing single embeddings
            try:
                return [self._embed_single(t) for t in texts]
            except Exception as e:
                raise RuntimeError(f"Ollama batch embedding failed: {str(e)}")
