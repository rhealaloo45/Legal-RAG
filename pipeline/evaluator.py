import re

class ResponseEvaluator:
    def evaluate(self, response_text: str, chunks: list, generator_citations: list, invalid_citations: list, hallucination_fallback: bool, tracer=None) -> dict:
        """Validates citations and performs n-gram grounding checks on the LLM output."""
        
        # Case 1: Insufficient evidence/hallucination fallback triggered
        if hallucination_fallback:
            if tracer:
                tracer.log_stage_data("citations_in_response", [])
                tracer.log_stage_data("invalid_citations", [])
                tracer.log_stage_data("ungrounded_sentences", [])
            return {
                "citations_valid": True,
                "invalid_citations": [],
                "ungrounded_sentences": [],
                "grounded": True
            }

        # Log citations to trace
        if tracer:
            tracer.log_stage_data("citations_in_response", generator_citations)
            tracer.log_stage_data("invalid_citations", invalid_citations)

        # Case 2: Grounding check (consecutive word overlap check)
        # Split output text into individual sentences
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', response_text) if s.strip()]
        
        # Prepare list of token strings for each chunk
        chunk_word_strings = []
        for chunk in chunks:
            words = re.findall(r'\w+', chunk["text"].lower())
            chunk_word_strings.append(" ".join(words))

        ungrounded_sentences = []

        for sentence in sentences:
            # Tokenize sentence words in lowercase
            words = re.findall(r'\w+', sentence.lower())
            if len(words) < 3:
                # Sentence is too short for a 3-word overlap; count as grounded
                continue

            # Extract 3-word trigrams from the sentence
            trigrams = []
            for i in range(len(words) - 2):
                trigrams.append(" ".join(words[i:i+3]))

            # Check if any trigram matches a segment in the source chunks
            is_grounded = False
            for trigram in trigrams:
                for chunk_str in chunk_word_strings:
                    if trigram in chunk_str:
                        is_grounded = True
                        break
                if is_grounded:
                    break

            if not is_grounded:
                ungrounded_sentences.append(sentence)

        if tracer:
            tracer.log_stage_data("ungrounded_sentences", ungrounded_sentences)

        citations_valid = (len(invalid_citations) == 0)
        grounded = (len(ungrounded_sentences) == 0)

        return {
            "citations_valid": citations_valid,
            "invalid_citations": invalid_citations,
            "ungrounded_sentences": ungrounded_sentences,
            "grounded": grounded
        }
