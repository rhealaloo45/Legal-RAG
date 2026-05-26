import chromadb
import config

class ChromaStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # Recommended distance metric for Nomic
        )

    def chunk_exists(self, chunk_id: str) -> bool:
        """Check if a chunk ID already exists in the collection."""
        res = self.collection.get(ids=[chunk_id], include=[])
        return len(res["ids"]) > 0

    def add_chunks(self, ids, embeddings, metadatas, documents):
        """Batch insert documents, embeddings, and metadatas into ChromaDB."""
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )

    def query(self, query_embedding, top_k):
        """Perform vector similarity search."""
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        return res

    def delete_by_doc_id(self, doc_id: str):
        """Delete all chunk entries associated with doc_id."""
        self.collection.delete(where={"doc_id": doc_id})

    def clear_all(self):
        """Delete all chunks in the collection."""
        res = self.collection.get(include=[])
        if res and res["ids"]:
            self.collection.delete(ids=res["ids"])

    def get_all_chunks(self):
        """Retrieve all ingested chunks, used to initialize BM25 index on startup."""
        res = self.collection.get(include=["documents", "metadatas"])
        return res

    def get_all_documents(self):
        """Extract a distinct list of ingested documents from all chunk metadata."""
        res = self.collection.get(include=["metadatas"])
        metadatas = res["metadatas"] or []
        
        docs = {}
        for meta in metadatas:
            doc_id = meta.get("doc_id")
            if not doc_id:
                continue
            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "filename": meta.get("filename", "unknown"),
                    "chunk_count": 0,
                    "ingested_at": meta.get("created_at", ""),
                    "file_type": meta.get("file_type", "")
                }
            docs[doc_id]["chunk_count"] += 1
            
        return list(docs.values())
