import os
import json
import time
import uuid
from datetime import datetime
from contextlib import contextmanager

class QueryTracer:
    def __init__(self, query: str):
        self.trace_id = str(uuid.uuid4())
        self.trace_data = {
            "trace_id": self.trace_id,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "query": query,
            "bm25_top5": [],
            "vector_top5": [],
            "rrf_top5": [],
            "reranker_top6": [],
            "confidence_scores": [],
            "chunks_passed_threshold": 0,
            "insufficient_evidence": False,
            "llm_model_used": "",
            "citations_in_response": [],
            "invalid_citations": [],
            "ungrounded_sentences": [],
            "latency_ms": {},
            "total_latency_ms": 0
        }
        self.start_time = time.time()

    @contextmanager
    def measure_latency(self, stage_name: str):
        """Context manager to measure latency of a specific stage in milliseconds."""
        start = time.time()
        try:
            yield
        finally:
            end = time.time()
            elapsed_ms = round((end - start) * 1000, 2)
            self.trace_data["latency_ms"][stage_name] = elapsed_ms

    def log_stage_data(self, key: str, value):
        """Log key-value stage data directly into the trace."""
        self.trace_data[key] = value

    def finalize(self):
        """Record total query execution time and save the trace to daily log file."""
        end_time = time.time()
        self.trace_data["total_latency_ms"] = round((end_time - self.start_time) * 1000, 2)
        
        # Determine log filename by current date
        today_str = datetime.utcnow().strftime("%Y-%m-%d")
        os.makedirs("traces", exist_ok=True)
        trace_file = os.path.join("traces", f"{today_str}.jsonl")
        
        # Append trace record to daily file
        with open(trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.trace_data) + "\n")
        
        return self.trace_id

def get_trace_by_id(trace_id: str) -> dict:
    """Search trace logs for a specific trace_id."""
    if not os.path.exists("traces"):
        return None
    
    # Search backwards from the most recent trace file
    files = sorted([f for f in os.listdir("traces") if f.endswith(".jsonl")], reverse=True)
    for filename in files:
        filepath = os.path.join("traces", filename)
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if data.get("trace_id") == trace_id:
                        return data
                except json.JSONDecodeError:
                    continue
    return None
