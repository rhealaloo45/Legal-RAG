import os
import sys
from flask import Flask, request, jsonify, render_template
import config
from store.chroma_store import ChromaStore
from store.bm25_store import BM25Store
from pipeline.embedder import OllamaEmbedder
from pipeline.ingestor import DocumentIngestor
from pipeline.retriever import HybridRetriever
from pipeline.reranker import CrossEncoderReranker
from pipeline.scorer import SourceScorer
from pipeline.generator import ConstrainedGenerator
from pipeline.evaluator import ResponseEvaluator
from utils.tracer import QueryTracer, get_trace_by_id

app = Flask(__name__)

# Fixed corpus path – all documents are read from this directory on startup
DOCS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Legal AI Tool - Tata Group")

# Initialize components
try:
    chroma_store = ChromaStore()
    bm25_store = BM25Store()
    embedder = OllamaEmbedder()
    ingestor = DocumentIngestor(chroma_store, bm25_store, embedder)
    retriever = HybridRetriever(chroma_store, bm25_store, embedder)
    
    # Initialize components (CrossEncoder model downloads if not cached)
    reranker = CrossEncoderReranker()
    scorer = SourceScorer()
    generator = ConstrainedGenerator()
    evaluator = ResponseEvaluator()
except Exception as e:
    print(f"CRITICAL: Failed to initialize pipeline components: {str(e)}")
    sys.exit(1)

def init_bm25():
    """Fetches all chunk documents from ChromaDB to construct the startup BM25 store."""
    try:
        print("Populating BM25 store from ChromaDB corpus...")
        res = chroma_store.get_all_chunks()
        corpus = []
        if res and "ids" in res and res["ids"]:
            ids = res["ids"]
            docs = res["documents"]
            metas = res["metadatas"]
            for idx in range(len(ids)):
                corpus.append({
                    "id": ids[idx],
                    "text": docs[idx],
                    "metadata": metas[idx]
                })
        bm25_store.build(corpus)
        print(f"BM25 store initialized successfully with {len(corpus)} chunks.")
    except Exception as e:
        print(f"Failed to populate BM25 store: {str(e)}")

def auto_ingest_corpus():
    """Recursively scans the fixed document folder and ingests all PDF/TXT files.
    
    Skips files that are already in ChromaDB (deduplication is handled by the ingestor).
    """
    if not os.path.isdir(DOCS_ROOT):
        print(f"WARNING: Document directory not found: {DOCS_ROOT}")
        print("The application will start with an empty corpus.")
        return

    supported_extensions = {".pdf", ".txt"}
    files_to_ingest = []

    for dirpath, _, filenames in os.walk(DOCS_ROOT):
        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext in supported_extensions:
                files_to_ingest.append(os.path.join(dirpath, fname))

    if not files_to_ingest:
        print("No PDF or TXT files found in the document directory.")
        return

    print(f"\n{'='*60}")
    print(f"Auto-Ingesting Tata Group Legal Corpus")
    print(f"Source: {DOCS_ROOT}")
    print(f"Files found: {len(files_to_ingest)}")
    print(f"{'='*60}\n")

    total_added = 0
    total_skipped = 0
    total_files_processed = 0

    for idx, filepath in enumerate(files_to_ingest):
        fname = os.path.basename(filepath)
        # Use relative path from DOCS_ROOT as the filename for better identification
        rel_path = os.path.relpath(filepath, DOCS_ROOT)
        ext = os.path.splitext(fname)[1].lower().strip(".")

        try:
            with open(filepath, "rb") as f:
                file_bytes = f.read()

            print(f"[{idx+1}/{len(files_to_ingest)}] Processing: '{rel_path}' ({len(file_bytes):,} bytes)...")
            res = ingestor.ingest_file(file_bytes, rel_path, ext)
            total_added += res["chunks_added"]
            total_skipped += res["duplicates_skipped"]
            total_files_processed += 1

            if res["chunks_added"] > 0:
                print(f"  -> Ingested: {res['chunks_added']} new chunks")
            else:
                print(f"  -> Already indexed ({res['duplicates_skipped']} duplicate chunks skipped)")

        except Exception as e:
            print(f"  -> ERROR ingesting '{rel_path}': {str(e)}")

    print(f"\n{'='*60}")
    print(f"Corpus Ingestion Complete")
    print(f"  Files processed: {total_files_processed}/{len(files_to_ingest)}")
    print(f"  New chunks added: {total_added}")
    print(f"  Duplicates skipped: {total_skipped}")
    print(f"{'='*60}\n")


# Build BM25 index (includes any newly ingested chunks)
init_bm25()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Tata Group Legal AI RAG Server")
    parser.add_argument("--ingest", action="store_true", help="Run full document corpus ingestion before starting server")
    args = parser.parse_args()

    if args.ingest:
        auto_ingest_corpus()
        # Rebuild BM25 if new chunks were added
        init_bm25()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/query", methods=["POST"])
def query():
    data = request.get_json() or {}
    query_text = data.get("query", "").strip()
    if not query_text:
        return jsonify({"error": "validation_failed", "detail": "Query cannot be empty"}), 400

    tracer = QueryTracer(query_text)

    # Stage 1: Retrieval (BM25 + Vector + RRF)
    try:
        with tracer.measure_latency("retrieval"):
            candidates = retriever.retrieve(query_text, tracer)
    except Exception as e:
        tracer.log_stage_data("insufficient_evidence", True)
        tracer.finalize()
        return jsonify({
            "error": "retrieval_failed", 
            "detail": f"Error during retrieval stage: {str(e)}"
        }), 503

    # Stage 2: Reranking (Cross-Encoder)
    try:
        with tracer.measure_latency("reranking"):
            reranked = reranker.rerank(query_text, candidates, tracer)
    except Exception as e:
        tracer.log_stage_data("insufficient_evidence", True)
        tracer.finalize()
        return jsonify({
            "error": "retrieval_failed", 
            "detail": f"Error during reranking stage: {str(e)}"
        }), 503

    # Stage 3: Source Confidence Scoring
    try:
        with tracer.measure_latency("scoring"):
            passed_chunks, insufficient = scorer.compute_scores(reranked, tracer)
    except Exception as e:
        tracer.log_stage_data("insufficient_evidence", True)
        tracer.finalize()
        return jsonify({
            "error": "retrieval_failed", 
            "detail": f"Error during scoring stage: {str(e)}"
        }), 503

    # Zero-hallucination guard: short-circuit LLM if evidence is insufficient
    if insufficient:
        tracer.log_stage_data("insufficient_evidence", True)
        trace_id = tracer.finalize()
        return jsonify({
            "answer": "INSUFFICIENT_EVIDENCE: The provided documents do not contain enough information to answer this question.",
            "citations": [],
            "confidence": 0.0,
            "trace_id": trace_id,
            "insufficient_evidence": True,
            "invalid_citations": []
        })

    # Stage 4: Constrained Generation (OpenRouter)
    try:
        with tracer.measure_latency("generation"):
            gen_res = generator.generate(query_text, passed_chunks, tracer)
    except Exception as e:
        tracer.log_stage_data("insufficient_evidence", True)
        tracer.finalize()
        return jsonify({
            "error": "generation_failed", 
            "detail": f"Error during LLM generation stage: {str(e)}"
        }), 503

    # Stage 5: Post-Generation Evaluation (Citation + Grounding Check)
    try:
        with tracer.measure_latency("evaluation"):
            eval_res = evaluator.evaluate(
                gen_res["answer"],
                passed_chunks,
                gen_res["citations"],
                gen_res["invalid_citations"],
                gen_res["hallucination_fallback"],
                tracer
            )
    except Exception as e:
        tracer.finalize()
        return jsonify({
            "error": "generation_failed", 
            "detail": f"Error during evaluation stage: {str(e)}"
        }), 503

    # Finalize observability trace
    trace_id = tracer.finalize()
    top_confidence = passed_chunks[0]["confidence_score"] if passed_chunks else 0.0

    return jsonify({
        "answer": gen_res["answer"],
        "citations": gen_res["citations"],
        "confidence": top_confidence,
        "trace_id": trace_id,
        "insufficient_evidence": gen_res["hallucination_fallback"],
        "invalid_citations": gen_res["invalid_citations"],
        "ungrounded_sentences": eval_res["ungrounded_sentences"]
    })

@app.route("/trace/<id>", methods=["GET"])
def get_trace(id):
    trace_data = get_trace_by_id(id)
    if not trace_data:
        return jsonify({"error": "trace_not_found", "detail": "Trace ID not found"}), 404
    return jsonify(trace_data)

@app.route("/docs", methods=["GET"])
def list_docs():
    """Returns the list of ingested documents (read-only, no delete)."""
    try:
        docs = chroma_store.get_all_documents()
        return jsonify(docs)
    except Exception as e:
        return jsonify({
            "error": "database_error", 
            "detail": f"Failed to list documents: {str(e)}"
        }), 500

@app.route("/ingest/refresh", methods=["POST"])
def refresh_ingest():
    """Clears the database and triggers a fresh ingest of the corpus."""
    try:
        print("Clearing ChromaDB collection...")
        chroma_store.clear_all()
        print("Clearing BM25 index...")
        bm25_store.clear_all()
        
        # Start the ingestion process
        auto_ingest_corpus()
        
        # Rebuild BM25 store from newly ingested data
        init_bm25()
        
        return jsonify({"status": "ok", "message": "Corpus refreshed successfully."})
    except Exception as e:
        print(f"Error during fresh ingest: {e}")
        return jsonify({
            "error": "ingestion_failed",
            "detail": f"Failed to refresh corpus: {str(e)}"
        }), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
