import fitz  # PyMuPDF
import hashlib
from datetime import datetime
from utils.chunker import RecursiveTokenSplitter
from utils.deduplicator import compute_hash
from store.chroma_store import ChromaStore
from store.bm25_store import BM25Store
from pipeline.embedder import OllamaEmbedder

class DocumentIngestor:
    def __init__(self, chroma_store: ChromaStore, bm25_store: BM25Store, embedder: OllamaEmbedder):
        self.chroma_store = chroma_store
        self.bm25_store = bm25_store
        self.embedder = embedder
        self.splitter = RecursiveTokenSplitter()
        self.ocr_reader = None

    def _get_ocr_reader(self):
        if self.ocr_reader is None:
            print("Initializing EasyOCR reader (this may take a moment)...")
            import easyocr
            self.ocr_reader = easyocr.Reader(['en'], gpu=False)
        return self.ocr_reader

    def ingest_file(self, file_bytes: bytes, filename: str, file_type: str) -> dict:
        """Ingests a file (.pdf or .txt) from bytes.
        
        Extracts chunks, deduplicates, embeds, and updates ChromaDB & BM25 indices.
        Returns ingestion statistics.
        """
        # doc_id is the SHA-256 hash of the entire raw file bytes
        doc_id = hashlib.sha256(file_bytes).hexdigest()

        chunks_to_process = []  # List of {"text": str, "page_number": int}

        if file_type == "pdf":
            try:
                # Open PDF from memory stream
                doc = fitz.open(stream=file_bytes, filetype="pdf")
                for page_idx in range(len(doc)):
                    page = doc[page_idx]
                    page_text = page.get_text()
                    
                    # If page has very little text, it might be a scanned image
                    if len(page_text.strip()) < 10:
                        print(f"    -> Low text volume on page {page_idx+1}, attempting OCR...")
                        try:
                            # Render page to an image
                            pix = page.get_pixmap(dpi=150)
                            import numpy as np
                            img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                            if pix.n == 4:
                                img_data = img_data[:, :, :3] # RGBA to RGB
                            
                            reader = self._get_ocr_reader()
                            ocr_result = reader.readtext(img_data, detail=0)
                            page_text = " ".join(ocr_result)
                        except Exception as ocr_e:
                            print(f"    -> OCR failed on page {page_idx+1}: {ocr_e}")

                    if not page_text.strip():
                        continue
                    
                    # Split page text into chunks
                    page_chunks = self.splitter.split_text(page_text)
                    for chunk_text in page_chunks:
                        chunks_to_process.append({
                            "text": chunk_text,
                            "page_number": page_idx + 1
                        })
            except Exception as e:
                raise ValueError(f"Failed to extract text from PDF: {str(e)}")
        elif file_type == "txt":
            try:
                # Decode text, fallback to ISO-8859-1 if UTF-8 fails
                try:
                    text = file_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    text = file_bytes.decode("latin-1")
                
                # Split whole text file into chunks
                txt_chunks = self.splitter.split_text(text)
                for chunk_text in txt_chunks:
                    chunks_to_process.append({
                        "text": chunk_text,
                        "page_number": 0
                    })
            except Exception as e:
                raise ValueError(f"Failed to parse text document: {str(e)}")
        else:
            raise ValueError(f"Unsupported file format: {file_type}")

        if not chunks_to_process:
            return {
                "status": "ok",
                "chunks_added": 0,
                "duplicates_skipped": 0,
                "doc_id": doc_id
            }

        # Arrays to build ChromaDB payload
        ids = []
        embeddings_payload_texts = []
        metadatas = []
        documents = []
        
        chunks_added = 0
        duplicates_skipped = 0
        created_at_iso = datetime.utcnow().isoformat() + "Z"
        
        new_bm25_chunks = []

        for idx, chunk_data in enumerate(chunks_to_process):
            text = chunk_data["text"]
            page_number = chunk_data["page_number"]
            chunk_hash = compute_hash(text)
            
            # Check if this exact chunk content is already indexed
            if self.chroma_store.chunk_exists(chunk_hash):
                duplicates_skipped += 1
                continue

            token_count = self.splitter.count_tokens(text)
            metadata = {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": idx,
                "page_number": page_number,
                "created_at": created_at_iso,
                "file_type": file_type,
                "trust_level": 1.0,
                "token_count": token_count,
                "chunk_hash": chunk_hash
            }

            ids.append(chunk_hash)
            embeddings_payload_texts.append(text)
            metadatas.append(metadata)
            documents.append(text)
            chunks_added += 1

            new_bm25_chunks.append({
                "id": chunk_hash,
                "text": text,
                "metadata": metadata
            })

        # Insert new chunks in batch
        if chunks_added > 0:
            embeddings = self.embedder.embed_documents(embeddings_payload_texts)
            self.chroma_store.add_chunks(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents
            )
            # Update BM25 index in memory
            self.bm25_store.add_chunks(new_bm25_chunks)

        return {
            "status": "ok",
            "chunks_added": chunks_added,
            "duplicates_skipped": duplicates_skipped,
            "doc_id": doc_id
        }
