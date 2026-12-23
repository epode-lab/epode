"""epode_lib: small, dependency-light, unit-tested building blocks shared by the Epode projects.

Sub-packages
    evalstats   statistics for comparing evaluation runs (paired tests, pass@k, answer-prior diagnostics)
    textqual    cheap per-document text-quality signals, Chinese punctuation repair, data health reports
    genqual     quality of generated text (repetition, stopping) and selection of verified samples
    train       checkpoint averaging and learning-rate schedules

Everything here runs on CPU; only ``train.averaging`` touches torch, and only when tensors are passed in.
"""

__version__ = "0.2.0"
