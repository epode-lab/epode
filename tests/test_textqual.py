"""epode_lib.textqual: Chinese punctuation repair, per-document signals and the health report. The cases come from defects
found in real web data: ASCII punctuation in Chinese, Traditional script, speaker-labelled synthetic dialogues, web
chrome, markup leftovers, quiz shells."""
import math

import pytest

from epode_lib.textqual import (
    HealthReport,
    doc_signals,
    fix_punctuation,
    flag_document,
    halfwidth_rate,
    health_report,
    traditional_rate,
)
from epode_lib.textqual.zh_punct import _TRADITIONAL_ONLY


@pytest.mark.parametrize("before, after", [
    ("今天天气很好,我们去公园吧.你觉得怎么样?", "今天天气很好，我们去公园吧。你觉得怎么样？"),
    ("共3项:苹果,香蕉;梨", "共3项：苹果，香蕉；梨"),
    ("圆周率约为3.14,半径是2.5米.", "圆周率约为3.14，半径是2.5米。"),                      # decimals survive
    ('他说"你好",然后走了(没有回头).', "他说“你好”，然后走了（没有回头）。"),
    ("速度是5km/h,比昨天快.", "速度是5km/h，比昨天快。"),
    ("增长了20%,创历史新高!", "增长了20%，创历史新高！"),
    ("第一行,\n第二行.", "第一行，\n第二行。"),
    ("RUP(Rational Unified Process)是一种方法.", "RUP（Rational Unified Process）是一种方法。"),   # a parenthetical
    ("函数f(x)在区间上连续,并且可导.", "函数f(x)在区间上连续，并且可导。"),                    # notation keeps ASCII
    ("见第11(b)条,以及g(a, b)的定义.", "见第11(b)条，以及g(a, b)的定义。"),
    ("使用`print(\"你好,世界\")`输出,然后结束.", "使用`print(\"你好,世界\")`输出，然后结束。"),   # inline code kept
    ("访问https://a.cn/x,y?z=1(2),详情见上.", "访问https://a.cn/x,y?z=1(2)，详情见上。"),        # URL kept
])
def test_fix_punctuation_repairs_chinese_context(before, after):
    fixed, n = fix_punctuation(before)
    assert fixed == after and n > 0
    assert fix_punctuation(fixed) == (fixed, 0)                      # idempotent


@pytest.mark.parametrize("text", [
    "Hello, world. This is fine! Is it? Yes: it is; (really) \"quoted\".",
    "x = f(a, b); print(\"你好\")",                                   # code line: brackets and quotes kept
    "详见 https://example.com/a?b=1,2&c=3.html",
    "版本 v1.2.3 发布于 2024.05.01",
    "时间:12:30",                                                    # a clock time, not a clause
    "",
])
def test_fix_punctuation_leaves_non_chinese_context_alone(text):
    assert fix_punctuation(text) == (text, 0)


def test_fix_punctuation_skips_fenced_code():
    text = "说明如下,请看:\n```python\ns = \"你好,世界.\"  # 注释,保持原样.\n```\n结束了,谢谢."
    fixed, n = fix_punctuation(text)
    assert fixed == "说明如下，请看：\n```python\ns = \"你好,世界.\"  # 注释,保持原样.\n```\n结束了，谢谢。"
    assert n == 4


def test_halfwidth_rate():
    assert halfwidth_rate("今天很好,我们走吧.") == 1.0
    assert halfwidth_rate("今天很好，我们走吧。") == 0.0
    assert halfwidth_rate("今天很好，我们走吧.") == 0.5
    assert math.isnan(halfwidth_rate("No Chinese here, at all."))


def test_traditional_rate_and_character_list():
    assert traditional_rate("這個問題與國際關係有關，我們還沒有討論過。") > 0.5
    assert traditional_rate("这个问题与国际关系有关，我们还没有讨论过。") == 0.0
    assert math.isnan(traditional_rate("plain English"))
    # GB2312 holds Simplified characters only, so no character of the Traditional-only list may be encodable in it.
    shared = [ch for ch in _TRADITIONAL_ONLY if _encodable(ch, "gb2312")]
    assert shared == []
    assert all(_encodable(ch, "big5") for ch in _TRADITIONAL_ONLY)


def _encodable(ch, codec):
    try:
        ch.encode(codec)
        return True
    except UnicodeEncodeError:
        return False


CLEAN_EN = (
    "The derivative of a function measures how its output changes as its input changes. For a function f, the derivative "
    "at a point is the slope of the tangent line there. Differentiation rules such as the product rule and the chain rule "
    "let us compute derivatives of complicated expressions from simpler ones, and they follow directly from the limit "
    "definition. A function that has a derivative at every point of an interval is called differentiable on that interval."
)
CLEAN_ZH = "导数描述函数的输出随输入变化的快慢。对于函数 f，某一点的导数就是该点切线的斜率。乘积法则和链式法则可以把复杂表达式的求导化为简单表达式的求导，它们都可以由极限定义直接推出。"


def test_clean_documents_carry_no_flag():
    assert flag_document(CLEAN_EN) == []
    assert flag_document(CLEAN_ZH) == []
    assert flag_document("") == ["empty"]


def test_flags_for_each_known_defect():
    half = "这家公司成立于2010年,总部设在上海.主要产品包括软件,硬件和服务;客户遍布全国.去年收入增长了两成,利润也有提高.今年计划继续扩张,目标是翻一番."
    assert flag_document(half) == ["halfwidth_punct"]
    assert flag_document(fix_punctuation(half)[0]) == []

    trad = "這個問題與國際關係有關，我們還沒有討論過。會議將於下週舉行，請各位準時參加並帶齊相關資料。"
    assert "traditional" in flag_document(trad)

    dialogue = "\n".join(f"**Participant {'AB'[i % 2]}:** I think the integral converges because the terms shrink quickly enough." for i in range(6))
    assert "dialogue_turns" in flag_document(dialogue)
    assert "dialogue_turns" not in flag_document("Student: one line of quoted speech in a real article.\n" + CLEAN_EN)

    chrome = "Log in or sign up to leave a comment. Subscribe to our newsletter. Privacy policy. Terms of service. All rights reserved. Click here to read more."
    assert "web_chrome" in flag_document(chrome)

    markup = "The function \\([text02.gif]\\) is defined as [text03.gif][br]where (I_M_G) denotes $P$ the value&nbsp;of x.<br>See <div class=\"a\">below</div>."
    assert "markup_leftover" in flag_document(markup)

    menu = "\n".join(["Home page of the mathematics department"] * 6 + ["Algebra one lessons and exercises for the first term"] * 6 + ["A single real sentence about fractions."])
    assert "repeated_lines" in flag_document(menu)

    quiz = "\n".join(f"{i}. ____ + ____ = ?" for i in range(1, 25))
    assert "short_lines" in flag_document(quiz)

    loop = " ".join(["the quick brown fox jumps over the lazy dog again"] * 30)
    assert "seq_rep_8" in flag_document(loop)


def test_code_is_not_punished_for_short_or_repeated_lines():
    code = "\n".join(["def f(x):", "    return x + 1", "", "def g(x):", "    return x + 2", ""] * 6)
    assert doc_signals(code)["code_share"] >= 0.3
    assert flag_document(code) == []


def test_health_report_rates_examples_and_regressions():
    bad = "这家公司成立于2010年,总部设在上海.主要产品包括软件,硬件和服务;客户遍布全国.去年收入增长了两成,利润也有提高."
    base = health_report([CLEAN_EN] * 95 + [bad] * 5)
    assert base.documents == 100 and math.isclose(base.flag_rate["halfwidth_punct"], 0.05)
    assert math.isclose(base.any_flag_rate, 0.05) and len(base.examples["halfwidth_punct"]) == 3
    assert 0 < base.flagged_char_share["halfwidth_punct"] < 0.05
    again = HealthReport.from_json(base.to_json())
    assert again == base and again.regressions(base) == {}
    worse = health_report([CLEAN_EN] * 60 + [bad] * 40)
    assert set(worse.regressions(base)) == {"halfwidth_punct"}
    assert base.regressions(worse) == {}


def test_health_report_sampling_is_deterministic_and_bounded():
    docs = [CLEAN_EN + str(i) for i in range(1000)]
    r1 = health_report(iter(docs), sample=50, seed=3)
    r2 = health_report(iter(docs), sample=50, seed=3)
    assert r1 == r2 and r1.documents == 50
    with pytest.raises(ValueError):
        health_report([])
