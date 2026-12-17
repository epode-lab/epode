"""Per-document quality signals that cost microseconds and need no model.

Each signal targets a defect that has actually been found in web-scale pretraining data and that generic filters
(length, language ID, exact dedup) do not catch:

    halfwidth_punct     Chinese written with ASCII punctuation (upstream NFKC)
    traditional         Traditional-script Chinese inside a Simplified corpus
    dialogue_turns      LLM-written "**Participant A:** ..." discussions sold as articles
    repeated_lines      navigation menus, table shells, repeated boilerplate
    markup_leftover     [br], (I_M_G), $P$, [text02.gif], stray HTML tags and entities
    web_chrome          log-in / cookie / subscribe / forum-header vocabulary
    seq_rep_8           share of repeated word 8-grams (template pages, loops)
    short_lines         worksheets and quiz shells: many very short lines
    code_share, latex_share, cjk_share, mean_line_len      descriptive, used to choose which thresholds apply

``doc_signals`` returns the raw numbers; ``flag_document`` applies thresholds and returns the names of the defects.
Thresholds are conservative defaults: tune them on a labelled sample of your own source before filtering with them.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Mapping, Optional

from .zh_punct import halfwidth_rate, traditional_rate

_CJK = re.compile("[\u4e00-\u9fff\u3400-\u4dbf]")
_SPEAKER = re.compile(
    r"^\s*(?:\*\*)?(Participant|Professor|Student|Speaker|Person|Interviewer|Interviewee|Teacher|Expert|Layman|Host|Guest|Moderator)"
    r"\s*[A-Z0-9]?\s*:?(?:\*\*)?\s*:", re.M)
_MARKUP = re.compile(
    r"\[br\]|\(I_M_G\)|\$P\$|\[[\w-]{1,24}\.(?:gif|png|jpe?g|svg)\]|</?(?:div|span|br|p|td|tr|table|img|font|a)\b[^>\n]{0,80}>"
    r"|&(?:nbsp|amp|lt|gt|quot|#\d{2,5});|<end>|\ufffd", re.I)
_CHROME = re.compile(
    r"\b(?:log ?in|sign ?up|sign in|register|cookies?|subscribe|newsletter|adblock\w*|privacy policy|terms of (?:use|service)"
    r"|all rights reserved|leave a comment|posts?:\s*\d|joined:\s*\w|share (?:this|on)|click here|read more)\b"
    r"|登录|注册|订阅|版权所有|上一篇|下一篇|点击查看|返回顶部|相关推荐", re.I)
_CODE_LINE = re.compile(
    r"^\s*(?:def |class |import |from \w+ import |#include|public |private |function |var |let |const |return\b|if \(|for \(|while \(|\}|\{)"
    r"|[;{}]\s*$")
_LATEX = re.compile(r"\\(?:frac|sum|int|sqrt|begin|end|alpha|beta|cdot|times|left|right|text|mathbf|mathrm)\b|\$[^$\n]{1,200}\$|\\\(|\\\[")
_WORD = re.compile(r"[A-Za-z0-9']+|[\u4e00-\u9fff\u3400-\u4dbf]")

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "halfwidth_punct": 0.30,     # with at least 5 marks after Chinese characters
    "traditional": 0.05,
    "dialogue_turns": 3,         # speaker-labelled turns in the first 6,000 characters
    "repeated_lines": 0.30,      # with at least 8 lines of 20+ characters
    "markup_leftover": 2.0,      # hits per 1,000 characters
    "web_chrome": 3.0,           # hits per 1,000 characters
    "seq_rep_8": 0.25,           # with at least 60 words
    "short_lines": 0.70,         # with at least 15 lines; share of non-empty lines under 25 characters
}


def _nan_to(x: float, default: float = 0.0) -> float:
    return default if isinstance(x, float) and math.isnan(x) else x


def doc_signals(text: str) -> Dict[str, float]:
    """Raw signal values of one document. All rates are in [0, 1] unless stated; counts are per 1,000 characters."""
    n = len(text)
    if n == 0:
        return {"chars": 0.0}
    lines = [ln.strip() for ln in text.split("\n")]
    nonempty = [ln for ln in lines if ln]
    long_lines = [ln for ln in nonempty if len(ln) >= 20]
    dup = sum(c - 1 for c in Counter(long_lines).values() if c > 1)
    words = _WORD.findall(text[:60_000])
    if len(words) >= 60:
        grams = [tuple(words[i:i + 8]) for i in range(len(words) - 7)]
        seq_rep = 1.0 - len(set(grams)) / len(grams)
    else:
        seq_rep = float("nan")
    cjk = len(_CJK.findall(text))
    per_k = 1000.0 / n
    return {
        "chars": float(n),
        "lines": float(len(nonempty)),
        "mean_line_len": sum(map(len, nonempty)) / max(len(nonempty), 1),
        "cjk_share": cjk / n,
        "halfwidth_punct": halfwidth_rate(text),
        "halfwidth_marks": float(len(re.findall(r"(?<=[\u4e00-\u9fff])[,;:!?.](?=[\u4e00-\u9fff\s]|$)", text, re.M))),
        "traditional": traditional_rate(text),
        "dialogue_turns": float(len(_SPEAKER.findall(text[:6000]))),
        "repeated_lines": dup / len(long_lines) if len(long_lines) >= 8 else float("nan"),
        "markup_leftover": len(_MARKUP.findall(text)) * per_k,
        "web_chrome": len(_CHROME.findall(text)) * per_k,
        "seq_rep_8": seq_rep,
        "short_lines": (sum(len(ln) < 25 for ln in nonempty) / len(nonempty)) if len(nonempty) >= 15 else float("nan"),
        "code_share": sum(bool(_CODE_LINE.search(ln)) for ln in nonempty) / max(len(nonempty), 1),
        "latex_share": min(1.0, sum(len(m) for m in _LATEX.findall(text)) / n) if "\\" in text or "$" in text else 0.0,
    }


def flag_document(
    text: str,
    thresholds: Optional[Mapping[str, float]] = None,
    signals: Optional[Mapping[str, float]] = None,
) -> List[str]:
    """Names of the defects found in one document (empty list when clean).

    Guards: the Chinese checks need Chinese text; ``short_lines`` and ``seq_rep_8`` are not applied to documents that
    are mostly code, where short and repeated lines are normal.
    """
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    s = signals if signals is not None else doc_signals(text)
    if s.get("chars", 0) == 0:
        return ["empty"]
    flags: List[str] = []
    is_code = s["code_share"] >= 0.3
    if s["cjk_share"] >= 0.2:
        if s["halfwidth_marks"] >= 5 and _nan_to(s["halfwidth_punct"]) >= th["halfwidth_punct"]:
            flags.append("halfwidth_punct")
        if _nan_to(s["traditional"]) >= th["traditional"]:
            flags.append("traditional")
    if s["dialogue_turns"] >= th["dialogue_turns"]:
        flags.append("dialogue_turns")
    if _nan_to(s["repeated_lines"]) >= th["repeated_lines"]:
        flags.append("repeated_lines")
    if s["markup_leftover"] >= th["markup_leftover"]:
        flags.append("markup_leftover")
    if s["web_chrome"] >= th["web_chrome"]:
        flags.append("web_chrome")
    if not is_code:
        if _nan_to(s["seq_rep_8"]) >= th["seq_rep_8"]:
            flags.append("seq_rep_8")
        if _nan_to(s["short_lines"]) >= th["short_lines"] and s["latex_share"] < 0.2:
            flags.append("short_lines")
    return flags
