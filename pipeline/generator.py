import re
import os
from openai import OpenAI
import config

class ConstrainedGenerator:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=config.OPENROUTER_API_KEY,
            default_headers={
                "HTTP-Referer": "http://localhost:5000",
                "X-Title": "Legal RAG System"
            }
        )

    def generate(self, query: str, chunks: list, tracer=None) -> dict:
        """Generates a response from the LLM, managing retry logic and citation parsing."""
        # Construct the sources representation
        sources_str = ""
        for i, chunk in enumerate(chunks):
            filename = chunk["metadata"].get("filename")
            chunk_index = chunk["metadata"].get("chunk_index")
            page_number = chunk["metadata"].get("page_number", 0)
            text = chunk["text"]
            sources_str += f"[{i+1}] File: {filename} | Chunk: {chunk_index} | Page: {page_number}\n{text}\n\n"

        system_prompt = (
            "You are a legal document assistant. Answer ONLY using the provided source chunks.\n"
            "Do NOT use external knowledge. Do NOT speculate. Do NOT fill gaps.\n"
            "For every claim you make, cite the source using [SOURCE: filename, chunk_index].\n"
            "If the provided sources do not contain sufficient information to answer, respond with exactly:\n"
            "\"INSUFFICIENT_EVIDENCE: The provided documents do not contain enough information to answer this question.\""
        )

        user_content = f"Query: {query}\n\nSources:\n{sources_str}Answer:"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]

        model = config.PRIMARY_LLM
        response_text = ""

        try:
            # Primary model call
            response_text = self._call_llm(model, messages)
        except Exception as e:
            raise RuntimeError(f"LLM ({model}) failed: {str(e)}")

        if tracer:
            tracer.log_stage_data("llm_model_used", model)

        response_text = response_text.strip()
        hallucination_fallback = False
        invalid_citations = []
        citations_in_response = []

        # Parse response for sufficiency and citations
        if response_text.startswith("INSUFFICIENT_EVIDENCE:"):
            hallucination_fallback = True
            response_text = "INSUFFICIENT_EVIDENCE: The provided documents do not contain enough information to answer this question."
        else:
            # Regular expression to match citation tags like [SOURCE: folder/file.txt, 2]
            citations = re.findall(r'\[SOURCE:\s*([^,\]\n]+?),\s*(\d+?)\s*\]', response_text)
            
            # Map valid source chunks to check against
            provided_chunks_map = {}
            for chunk in chunks:
                fn = chunk["metadata"].get("filename")
                ci = int(chunk["metadata"].get("chunk_index"))
                provided_chunks_map[(fn, ci)] = chunk
                # Also register base name mapping in case LLM removes directory paths
                base_fn = os.path.basename(fn)
                provided_chunks_map[(base_fn, ci)] = chunk

            for citation in citations:
                fn_val = citation[0].strip()
                ci_val = int(citation[1].strip())
                citations_in_response.append({"filename": fn_val, "chunk_index": ci_val})

                # Check if citation maps to any of the retrieved chunks
                if (fn_val, ci_val) not in provided_chunks_map:
                    invalid_citations.append({"filename": fn_val, "chunk_index": ci_val})

        return {
            "answer": response_text,
            "hallucination_fallback": hallucination_fallback,
            "citations": citations_in_response,
            "invalid_citations": invalid_citations
        }

    def _call_llm(self, model: str, messages: list) -> str:
        completion = self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE
        )
        return completion.choices[0].message.content
