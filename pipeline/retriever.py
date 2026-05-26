import concurrent.futures
from store.chroma_store import ChromaStore
from store.bm25_store import BM25Store
from pipeline.embedder import OllamaEmbedder
import config

class HybridRetriever:
    def __init__(self, chroma_store: ChromaStore, bm25_store: BM25Store, embedder: OllamaEmbedder):
        self.chroma_store = chroma_store
        self.bm25_store = bm25_store
        self.embedder = embedder

    def retrieve(self, query: str, tracer=None) -> list:
        """Runs BM25 and vector retrieval in parallel, fuses results using Reciprocal Rank Fusion (RRF),

        and returns the top 30 chunks.
        """
        bm25_results = []
        vector_results = []

        def run_bm25():
            nonlocal bm25_results
            try:
                bm25_results = self.bm25_store.query(query, config.BM25_TOP_K)
            except Exception as e:
                # Log retrieve errors to trace/console; handled by thread runner
                print(f"BM25 retrieve failed: {str(e)}")

        def run_vector():
            nonlocal vector_results
            try:
                query_emb = self.embedder.embed_query(query)
                chroma_res = self.chroma_store.query(query_emb, config.VECTOR_TOP_K)
                
                # Format to uniform candidate list
                if chroma_res and len(chroma_res["ids"]) > 0:
                    ids = chroma_res["ids"][0]
                    docs = chroma_res["documents"][0]
                    metas = chroma_res["metadatas"][0]
                    distances = chroma_res["distances"][0]
                    
                    for idx in range(len(ids)):
                        vector_results.append({
                            "id": ids[idx],
                            "text": docs[idx],
                            "metadata": metas[idx],
                            "distance": float(distances[idx])
                        })
            except Exception as e:
                print(f"Vector retrieve failed: {str(e)}")

        # Parallelize the queries
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(run_bm25),
                executor.submit(run_vector)
            ]
            concurrent.futures.wait(futures)

        # Record candidates to tracer for observability
        if tracer:
            tracer.log_stage_data("bm25_top5", bm25_results[:5])
            tracer.log_stage_data("vector_top5", vector_results[:5])

        # Perform reciprocal rank fusion (RRF)
        fused = self._reciprocal_rank_fusion(bm25_results, vector_results)

        if tracer:
            tracer.log_stage_data("rrf_top5", fused[:5])

        return fused[:30]

    def _reciprocal_rank_fusion(self, bm25_results: list, vector_results: list, k: int = 60) -> list:
        fusion_map = {}

        # Map BM25 ranks (1-indexed)
        for rank, item in enumerate(bm25_results):
            chunk_id = item["id"]
            if chunk_id not in fusion_map:
                fusion_map[chunk_id] = {"item": item, "bm25_rank": None, "vector_rank": None}
            fusion_map[chunk_id]["bm25_rank"] = rank + 1

        # Map Vector ranks (1-indexed)
        for rank, item in enumerate(vector_results):
            chunk_id = item["id"]
            if chunk_id not in fusion_map:
                fusion_map[chunk_id] = {"item": item, "bm25_rank": None, "vector_rank": None}
            fusion_map[chunk_id]["vector_rank"] = rank + 1

        fused_results = []
        for chunk_id, info in fusion_map.items():
            rrf_score = 0.0
            if info["bm25_rank"] is not None:
                rrf_score += 1.0 / (k + info["bm25_rank"])
            if info["vector_rank"] is not None:
                rrf_score += 1.0 / (k + info["vector_rank"])
            
            # Construct fused document representation
            item_copy = dict(info["item"])
            item_copy["rrf_score"] = rrf_score
            fused_results.append(item_copy)

        # Sort descending by RRF score
        fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)
        return fused_results
