import config
from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    def __init__(self):
        # Model will download/load on instantiation
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def rerank(self, query: str, candidate_chunks: list, tracer=None) -> list:
        """Reranks the candidates using the CrossEncoder model and returns the top 10."""
        if not candidate_chunks:
            return []

        # Prepare pairs for cross-encoder inference
        pairs = [(query, chunk["text"]) for chunk in candidate_chunks]
        
        # Run inference
        scores = self.model.predict(pairs)

        # Assign reranker scores to chunks, converting numpy float to native float for JSON logs
        for idx, score in enumerate(scores):
            candidate_chunks[idx]["reranker_score"] = float(score)

        # Sort descending by cross-encoder score
        candidate_chunks.sort(key=lambda x: x["reranker_score"], reverse=True)

        # Keep only the top reranked items
        reranked_docs = candidate_chunks[:config.RERANKER_TOP_K]

        if tracer:
            tracer.log_stage_data("reranker_top6", reranked_docs[:6])

        return reranked_docs
