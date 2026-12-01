"""Factories for uncompressed and fixed-ratio Knorm baselines."""
def make_baseline(compression: float):
    if compression == 0:
        return None
    try:
        from kvpress import KnormPress
    except ImportError as exc:
        raise RuntimeError("KVPress is required; install requirements.txt") from exc
    return KnormPress(compression_ratio=compression)
