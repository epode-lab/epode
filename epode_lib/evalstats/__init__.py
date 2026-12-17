"""Statistics for evaluation runs: is a difference between two models real?"""

from .decide import GateResult, benjamini_hochberg, holm, regression_gate
from .items import read_items
from .paired import (
    PairedResult,
    compare_runs,
    mcnemar_exact,
    mean_stderr,
    min_detectable_difference,
    paired_bootstrap,
)
from .passk import pass_at_k, pass_at_k_table
from .prior import BinarySummary, auc, binary_summary, prior_shift_report

__all__ = [
    "BinarySummary",
    "GateResult",
    "benjamini_hochberg",
    "holm",
    "read_items",
    "regression_gate",
    "PairedResult",
    "auc",
    "binary_summary",
    "compare_runs",
    "mcnemar_exact",
    "mean_stderr",
    "min_detectable_difference",
    "paired_bootstrap",
    "pass_at_k",
    "pass_at_k_table",
    "prior_shift_report",
]
