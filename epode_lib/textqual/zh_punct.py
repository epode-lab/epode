"""Chinese punctuation: measure and repair half-width marks, and estimate the share of Traditional script.

Chinese text should carry full-width punctuation (， 。 ； ： ！ ？ （ ） “ ”). Web corpora often arrive with ASCII marks in
their place, usually because an upstream step applied Unicode NFKC normalisation, which maps every full-width form to its
ASCII equivalent. A model trained on such text writes Chinese with ASCII commas.

``fix_punctuation`` restores full-width marks. Every rule is conditioned on Chinese context, so code, numbers, URLs,
decimals such as 3.14, and English sentences are left alone:

  1. , ; : ! ?  directly after a Chinese character or a Chinese closing mark, and followed by a Chinese character, a
     Chinese opening mark, white space or the end of the line
  2. , ; ! ?    after a digit, a Latin letter, % or a closing bracket, and directly followed by a Chinese character
  3. .          after a Chinese character or a Chinese closing mark, and followed by a Chinese character, a quote, white
                space or the end of the line
  4. ( ... )    with at most 80 characters inside, when the inside contains Chinese or the bracket touches a Chinese
                character
  5. "..."      with at most 120 characters inside that contain Chinese

Rules 4 and 5 run first and are skipped on lines that look like code or markup (they contain { } = < > \\ _ or `).
A short ASCII argument right after a letter or digit, as in f(x) or 11(b), is notation and keeps its brackets. Text in
fenced code blocks, in inline code and in URLs is never changed.
"""

from __future__ import annotations

import re
from typing import Tuple

_C = "\u4e00-\u9fff\u3400-\u4dbf"                     # CJK Unified Ideographs and Extension A
_MAP = {",": "\uff0c", ";": "\uff1b", ":": "\uff1a", "!": "\uff01", "?": "\uff1f"}
_R1 = re.compile(rf"(?<=[{_C}\u201d\u2019\uff09\u300b\u300d\u300f\u3011])([,;:!?])(?=[{_C}\u201c\u2018\uff08\u300a\u300c\u300e\u3010\s]|$)", re.M)
_R2 = re.compile(rf"(?<=[0-9A-Za-z%)\]\uff09])([,;!?])(?=[{_C}\u201c\u2018\uff08\u300a\u300c\u300e\u3010])")
_R3 = re.compile(rf"(?<=[{_C}\u201d\u2019\uff09\u300b])\.(?=[{_C}\u201d\u2019\u201c]|\s)|(?<=[{_C}\u201d\u2019\uff09\u300b])\.$", re.M)
_R4 = re.compile(r"\(([^()\n]{1,80})\)")
_R5 = re.compile(r'"([^"\n]{1,120})"')
_HAS_C = re.compile(rf"[{_C}]")
_CODE_LINE = re.compile(r"[{}=<>\\_`]|https?:|www\.")
_FENCE = re.compile(r"^\s*(```|~~~)")
# Spans inside a line that are never changed: inline code and URLs.
_PROTECT = re.compile(r"`[^`\n]*`|(?:https?://|www\.)[^\s\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]*[^\s\u4e00-\u9fff\u3000-\u303f\uff00-\uffef.,;:!?)\]]")
# A short ASCII argument directly after a letter or digit is notation, not a parenthetical: f(x), g(a, b), 11(b).
_ARG = re.compile(r"[A-Za-z0-9+\-*/^., ]{1,5}")

# Marks that follow a Chinese character: ASCII form and full-width form.
_HALF_AFTER_C = re.compile(rf"(?<=[{_C}])[,;:!?](?=[{_C}\s]|$)|(?<=[{_C}])\.(?=[{_C}\s]|$)", re.M)
_FULL_MARK = re.compile("[\uff0c\u3002\uff1b\uff1a\uff01\uff1f]")

# High-frequency characters that exist only in Traditional script (their Simplified forms differ). Characters that
# are also legitimate in Simplified text (著, 乾, 於, 餘, 藉, 瞭, 徵, 鍾, 後, 繁 ...) are deliberately left out; the unit test
# checks that none of the listed characters can be encoded in GB2312.
_TRADITIONAL_ONLY = frozenset(
    "們這個來時會說國學對發經過還沒為與關開長問題現實點機東車門間業產電當從體應動進種義親見覺認識讓請無樣氣邊遠運選達華萬歲幾"
    "處傳專導數據變訊網頁圖書記語讀寫買賣錢飛馬魚鳥龍風雲寶帶師帥聽壓歷眾衛視觀計設許論證調謝資質軟轉輕農連邏郵醫釋鐵錯銀陽"
    "隊際雜離難響類顯養館驗麼黃黨齊裡並場報紙級組織結給統線練縣總繼續維綱緊纖約紅純細絕經綜綠編緣網聯聲職聖腦臺興舉舊"
    "藝藥蘭處號蟲術衝補製複規親覽訂討訓設試話該詳課誰講護讚貝負貨責貴費賽贏趕跡輪較載輸辦農邊遲適遺鄉釣針鋼錄鍵鏡門閉開閒"
    "間閱闊陣陰陳陸險雙雖雞靈靜頂頃項順須預頑頓領頭頻題額顏願類顧飯飲館馬駐騎驚驗體髮鬥鬧魯鮮麗麥點齒龜"
)


def _fix_line(line: str) -> Tuple[str, int]:
    """Repair one line that contains Chinese and is outside a fenced code block.

    Every replacement swaps one character for one character, so positions never move; a match that starts inside inline
    code or a URL is left as it is.
    """
    spans = [m.span() for m in _PROTECT.finditer(line)] if ("`" in line or "://" in line or "www." in line) else []

    def protected(i: int) -> bool:
        return any(a <= i < b for a, b in spans)

    changed = 0
    # Brackets and quotes first: once they are full-width, a comma or stop that follows them is in Chinese context.
    if not _CODE_LINE.search(line):
        src = line

        def _paren(m: "re.Match[str]") -> str:
            nonlocal changed
            s, e = m.start(), m.end()
            inner = m.group(1)
            if protected(s) or protected(e - 1):
                return m.group(0)
            if not _HAS_C.search(inner):
                if s > 0 and src[s - 1].isascii() and src[s - 1].isalnum() and _ARG.fullmatch(inner):
                    return m.group(0)                        # f(x), 11(b): notation stays ASCII
                touches = (s > 0 and _HAS_C.match(src[s - 1])) or (e < len(src) and _HAS_C.match(src[e]))
                if not touches:
                    return m.group(0)
            changed += 1
            return "\uff08" + inner + "\uff09"

        def _quote(m: "re.Match[str]") -> str:
            nonlocal changed
            if _HAS_C.search(m.group(1)) and not (protected(m.start()) or protected(m.end() - 1)):
                changed += 1
                return "\u201c" + m.group(1) + "\u201d"
            return m.group(0)

        line = _R5.sub(_quote, _R4.sub(_paren, src))

    def _mark(m: "re.Match[str]") -> str:
        nonlocal changed
        if protected(m.start()):
            return m.group(0)
        changed += 1
        return _MAP.get(m.group(0), "\u3002")

    for pattern in (_R1, _R2, _R3):
        line = pattern.sub(_mark, line)
    return line, changed


def fix_punctuation(text: str) -> Tuple[str, int]:
    """Return ``(repaired text, number of marks changed)``."""
    if not text or not _HAS_C.search(text):
        return text, 0
    total = 0
    out = []
    fenced = False
    for line in text.split("\n"):
        if _FENCE.match(line):
            fenced = not fenced
        elif not fenced and _HAS_C.search(line):
            line, k = _fix_line(line)
            total += k
        out.append(line)
    return "\n".join(out), total


def halfwidth_rate(text: str) -> float:
    """Share of sentence punctuation after Chinese characters that is ASCII instead of full-width.

    0.0 for well-formed Chinese, close to 1.0 for text that went through NFKC. NaN when the text has no such mark (for
    example English text), so that callers can tell "clean" from "not applicable".
    """
    half = len(_HALF_AFTER_C.findall(text))
    full = len(_FULL_MARK.findall(text))
    return half / (half + full) if half + full else float("nan")


def traditional_rate(text: str) -> float:
    """Share of Chinese characters that exist only in Traditional script; NaN when there is no Chinese.

    Simplified text scores near zero (only quoted names and titles contribute); running Traditional text scores far
    above the 0.05 used as the default document threshold, because the list holds the most frequent characters.
    """
    cjk = _HAS_C.findall(text)
    if not cjk:
        return float("nan")
    return sum(ch in _TRADITIONAL_ONLY for ch in cjk) / len(cjk)
