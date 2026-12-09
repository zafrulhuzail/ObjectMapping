"""Additive semantic search over the existing Unity/CLIP evidence pipeline."""
from .store import SemanticStore
from .service import SemanticSearchService

__all__ = ['SemanticStore', 'SemanticSearchService']
