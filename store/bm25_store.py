import re
import threading
from rank_bm25 import BM25Okapi

class BM25Store:
    def __init__(self):
        self.lock = threading.Lock()
        self.corpus = []             # List of dicts: {"id": str, "text": str, "metadata": dict}
        self.tokenized_corpus = []   # List of lists of tokens
        self.bm25 = None             # BM25Okapi instance

    def _tokenize(self, text: str) -> list:
        """Simple word tokenizer that normalizes text to lowercase."""
        return re.findall(r'\w+', text.lower())

    def build(self, corpus):
        """Build/rebuild the BM25 index on a fresh corpus."""
        with self.lock:
            self.corpus = list(corpus)
            if not self.corpus:
                self.bm25 = None
                self.tokenized_corpus = []
                return
            
            self.tokenized_corpus = [self._tokenize(chunk["text"]) for chunk in self.corpus]
            self.bm25 = BM25Okapi(self.tokenized_corpus)

    def add_chunks(self, chunks):
        """Append new chunks and rebuild the BM25 index."""
        with self.lock:
            self.corpus.extend(chunks)
            self.tokenized_corpus = [self._tokenize(chunk["text"]) for chunk in self.corpus]
            self.bm25 = BM25Okapi(self.tokenized_corpus)

    def remove_by_doc_id(self, doc_id: str):
        """Filter out chunks belonging to doc_id and rebuild the BM25 index."""
        with self.lock:
            self.corpus = [chunk for chunk in self.corpus if chunk["metadata"].get("doc_id") != doc_id]
            if not self.corpus:
                self.bm25 = None
                self.tokenized_corpus = []
                return
            
            self.tokenized_corpus = [self._tokenize(chunk["text"]) for chunk in self.corpus]
            self.bm25 = BM25Okapi(self.tokenized_corpus)

    def clear_all(self):
        """Clear all chunks from the BM25 store."""
        with self.lock:
            self.corpus = []
            self.tokenized_corpus = []
            self.bm25 = None

    def query(self, text: str, top_k: int) -> list:
        """Retrieve the top_k matching chunks with their BM25 score."""
        with self.lock:
            if not self.bm25 or not self.corpus:
                return []
            
            tokenized_query = self._tokenize(text)
            scores = self.bm25.get_scores(tokenized_query)
            
            results = []
            for idx, score in enumerate(scores):
                chunk = self.corpus[idx]
                results.append({
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "score": float(score)
                })
                
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:top_k]
