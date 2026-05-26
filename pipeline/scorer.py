import math
from datetime import datetime, timezone
import config

class SourceScorer:
    def __init__(self):
        self.threshold = config.CONFIDENCE_THRESHOLD

    def _sigmoid(self, x: float) -> float:
        """Applies sigmoid to map real-valued Cross-Encoder logits to [0.0, 1.0]."""
        try:
            return 1.0 / (1.0 + math.exp(-x))
        except OverflowError:
            return 0.0 if x < 0 else 1.0

    def compute_scores(self, top_chunks: list, tracer=None) -> tuple:
        """Computes confidence scores for the top candidate chunks.
        
        Filters chunks below the threshold, and checks for evidence sufficiency.
        Returns: (passed_chunks_list, insufficient_evidence_bool)
        """
        if not top_chunks:
            if tracer:
                tracer.log_stage_data("insufficient_evidence", True)
                tracer.log_stage_data("chunks_passed_threshold", 0)
            return [], True

        total_chunks = len(top_chunks)
        
        # Count occurrences of doc_id for corroboration
        doc_counts = {}
        for chunk in top_chunks:
            doc_id = chunk["metadata"].get("doc_id")
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

        scored_chunks = []
        for chunk in top_chunks:
            metadata = chunk["metadata"]
            
            # A. Normalize reranker score
            reranker_score = chunk.get("reranker_score", 0.0)
            norm_reranker = self._sigmoid(reranker_score)

            # B. Trust level (1.0 default)
            trust_level = float(metadata.get("trust_level", 1.0))

            # C. Freshness score decay (1.0 if <30 days, decays to 0.5 at 365 days, 0.5 if >365 days)
            created_at_str = metadata.get("created_at", "")
            freshness = 1.0
            if created_at_str:
                try:
                    if created_at_str.endswith("Z"):
                        created_at_str = created_at_str[:-1] + "+00:00"
                    ingested_time = datetime.fromisoformat(created_at_str)
                    now = datetime.now(timezone.utc)
                    delta_days = (now - ingested_time).days
                    
                    if delta_days < 30:
                        freshness = 1.0
                    elif delta_days >= 365:
                        freshness = 0.5
                    else:
                        # Linear decay from 1.0 to 0.5 over 335 days
                        freshness = 1.0 - 0.5 * (delta_days - 30) / 335.0
                except Exception:
                    freshness = 1.0

            # D. Corroboration score
            doc_id = metadata.get("doc_id")
            corroboration = doc_counts.get(doc_id, 0) / total_chunks if total_chunks > 0 else 0.0

            # E. Combined confidence formula
            confidence = (
                0.4 * norm_reranker
                + 0.3 * trust_level
                + 0.2 * freshness
                + 0.1 * corroboration
            )

            # Store the computed attributes
            chunk_copy = dict(chunk)
            chunk_copy["confidence_score"] = round(confidence, 4)
            chunk_copy["freshness_score"] = round(freshness, 4)
            chunk_copy["corroboration_score"] = round(corroboration, 4)
            chunk_copy["normalized_reranker_score"] = round(norm_reranker, 4)
            scored_chunks.append(chunk_copy)

        # Log all confidence scores to tracer
        if tracer:
            tracer.log_stage_data("confidence_scores", [
                {
                    "id": c["id"],
                    "filename": c["metadata"].get("filename"),
                    "score": c["confidence_score"]
                }
                for c in scored_chunks
            ])

        # Filter chunks by threshold
        passed_chunks = [c for c in scored_chunks if c["confidence_score"] >= self.threshold]
        
        # Sort passed chunks by confidence score descending
        passed_chunks.sort(key=lambda x: x["confidence_score"], reverse=True)

        if tracer:
            tracer.log_stage_data("chunks_passed_threshold", len(passed_chunks))

        # System requires at least 2 chunks passing the threshold
        insufficient_evidence = len(passed_chunks) < 2
        
        if tracer:
            tracer.log_stage_data("insufficient_evidence", insufficient_evidence)

        # Returns top 6 passed chunks
        return passed_chunks[:6], insufficient_evidence
