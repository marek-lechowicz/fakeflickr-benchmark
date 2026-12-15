"""Utilities for the FakeFlickr dataset (https://huggingface.co/datasets/marek-lechowicz/FakeFlickr)."""
from .composite import PasteBackground, iter_composites, join_by_key, paste_background

__all__ = ["PasteBackground", "iter_composites", "join_by_key", "paste_background"]
