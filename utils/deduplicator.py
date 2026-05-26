import hashlib

def compute_hash(text: str) -> str:
    """Compute sha256 hash of a given string (chunk text or file contents)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
