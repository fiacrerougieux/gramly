"""grams-per-token: carbon per token for LLM calls.

The wheel installs this file as grams_per_token/__init__.py; in a checkout the modules sit at the
repository root and are imported by their own names.
"""
from .token_carbon import __version__, footprint, footprint_from_response, normalize_response

__all__ = ["__version__", "footprint", "footprint_from_response", "normalize_response"]
