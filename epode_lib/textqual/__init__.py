"""Cheap text-quality signals and repairs for pretraining data."""

from .report import HealthReport, health_report
from .signals import DEFAULT_THRESHOLDS, doc_signals, flag_document
from .zh_punct import fix_punctuation, halfwidth_rate, traditional_rate

__all__ = [
    "DEFAULT_THRESHOLDS",
    "HealthReport",
    "doc_signals",
    "fix_punctuation",
    "flag_document",
    "halfwidth_rate",
    "health_report",
    "traditional_rate",
]
