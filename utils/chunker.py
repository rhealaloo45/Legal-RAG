import tiktoken
from typing import List

class RecursiveTokenSplitter:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 60, encoding_name: str = "cl100k_base"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)
        # Separators ranked from highest to lowest preference
        self.separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def count_tokens(self, text: str) -> int:
        """Returns the number of tokens in the given text."""
        return len(self.encoding.encode(text))

    def split_text(self, text: str) -> List[str]:
        """Splits the text into chunks of at most chunk_size tokens with chunk_overlap tokens overlap."""
        return self._split_text(text, self.separators)

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        # If the entire text is already small enough, return it
        if self.count_tokens(text) <= self.chunk_size:
            return [text]

        # Find the best separator that exists in the text
        separator = ""
        next_separators = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                next_separators = separators[i+1:]
                break
            if sep in text:
                separator = sep
                next_separators = separators[i+1:]
                break

        # Perform the split
        if separator != "":
            splits = text.split(separator)
        else:
            # Fallback to character split if no separators match
            splits = list(text)

        chunks = []
        current_pieces = []
        current_tokens = 0

        for split in splits:
            # Reconstruct the string with the separator. 
            # The separator is only prefixed if there are already items in the current chunk.
            split_text = split if separator == "" or len(current_pieces) == 0 else separator + split
            split_tokens = self.count_tokens(split_text)

            # If a single split is larger than the chunk size, split it recursively
            if split_tokens > self.chunk_size:
                # Flush the current chunk accumulator first
                if current_pieces:
                    chunks.append("".join(current_pieces))
                    current_pieces = []
                    current_tokens = 0
                
                # Split this large segment recursively using the remaining separators
                sub_splits = self._split_text(split, next_separators)
                for sub_split in sub_splits:
                    sub_split_tokens = self.count_tokens(sub_split)
                    if current_tokens + sub_split_tokens <= self.chunk_size:
                        current_pieces.append(sub_split)
                        current_tokens += sub_split_tokens
                    else:
                        if current_pieces:
                            chunks.append("".join(current_pieces))
                        current_pieces = [sub_split]
                        current_tokens = sub_split_tokens
            else:
                if current_tokens + split_tokens <= self.chunk_size:
                    current_pieces.append(split_text)
                    current_tokens += split_tokens
                else:
                    # Flush the current chunk
                    if current_pieces:
                        chunks.append("".join(current_pieces))
                    
                    # Create the overlap by walking backward from the end of the flushed chunk
                    overlap_pieces = []
                    overlap_tokens = 0
                    for item in reversed(current_pieces):
                        item_tokens = self.count_tokens(item)
                        if overlap_tokens + item_tokens <= self.chunk_overlap:
                            overlap_pieces.insert(0, item)
                            overlap_tokens += item_tokens
                        else:
                            break
                    
                    current_pieces = overlap_pieces + [split_text]
                    current_tokens = overlap_tokens + split_tokens

        # Flush any remaining pieces
        if current_pieces:
            chunks.append("".join(current_pieces))

        # Filter out empty and whitespace-only chunks
        return [c.strip() for c in chunks if c.strip()]
