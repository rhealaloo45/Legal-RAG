import os
import sys
from utils.chunker import RecursiveTokenSplitter
from utils.deduplicator import compute_hash
from store.chroma_store import ChromaStore
from store.bm25_store import BM25Store
from pipeline.scorer import SourceScorer

def test_chunker():
    print("--- Testing Recursive Chunker ---")
    splitter = RecursiveTokenSplitter(chunk_size=100, chunk_overlap=20)
    text = (
        "This is paragraph one of the compliance documentation. It contains multiple sentences "
        "and details legal requirements. We need to make sure this splits correctly.\n\n"
        "This is paragraph two. It specifies the confidence scoring criteria. For example, "
        "relevance score has a weight of 0.4, trust level has a weight of 0.3, freshness is 0.2, "
        "and corroboration is 0.1. The total threshold is 0.45."
    )
    chunks = splitter.split_text(text)
    print(f"Total chunks generated: {len(chunks)}")
    for idx, c in enumerate(chunks):
        print(f"Chunk {idx+1} ({splitter.count_tokens(c)} tokens):")
        print(f"  {repr(c)}")
    return chunks

def test_deduplicator(chunks):
    print("\n--- Testing Deduplicator ---")
    hashes = [compute_hash(c) for c in chunks]
    print(f"Unique chunk hashes count: {len(set(hashes))}")
    if len(hashes) == len(set(hashes)):
        print("Deduplication hashes generated successfully.")
    else:
        print("Warning: Duplicate hashes detected on unique text chunks.")
    return hashes

def test_stores(chunks):
    print("\n--- Testing Store and In-Memory Indexing ---")
    # Redirect ChromaDB persist dir for temporary testing
    os.environ["CHROMA_PERSIST_DIR"] = "./chroma_db_test"
    os.environ["COLLECTION_NAME"] = "test_collection"
    
    bm25 = BM25Store()
    
    # Construct corpus
    bm25_corpus = []
    for idx, chunk in enumerate(chunks):
        chunk_hash = compute_hash(chunk)
        bm25_corpus.append({
            "id": chunk_hash,
            "text": chunk,
            "metadata": {
                "doc_id": "test_doc_123",
                "filename": "compliance_guide.txt",
                "chunk_index": idx,
                "page_number": 0,
                "created_at": "2026-05-25T00:00:00Z",
                "file_type": "txt",
                "trust_level": 1.0,
                "token_count": len(chunk.split())
            }
        })
    
    bm25.build(bm25_corpus)
    print("BM25 local index built.")
    
    # Query index
    query = "confidence scoring criteria weight"
    bm25_res = bm25.query(query, top_k=2)
    print(f"BM25 Search for query '{query}':")
    for r in bm25_res:
        print(f"  Score: {r['score']:.4f} | Chunk: {repr(r['text'][:80])}...")

    # Clean up test database directory
    if os.path.exists("./chroma_db_test"):
        import shutil
        try:
            shutil.rmtree("./chroma_db_test")
        except Exception:
            pass

def main():
    chunks = test_chunker()
    test_deduplicator(chunks)
    test_stores(chunks)
    print("\n--- All local tests completed successfully ---")

if __name__ == "__main__":
    main()
