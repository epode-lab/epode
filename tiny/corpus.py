"""The data of Tiny Epode: generated here from a seed, so it needs no download and carries no third-party text (CC0-1.0).

  pretraining   plain-text documents (capital-city facts, sums and products written out, a number read and repeated, short
                templated stories) and the same kind
                of facts as chat conversations, so that the chat control tokens are trained before fine-tuning
  sft           chat rows: questions about capitals and sums, and calculator calls in the Hermes tool format followed by the answer
  dpo           preference pairs: the short correct reply against the same reply repeated (the repetition a small model falls into)
  rl            sum questions from the training sums, for GRPO with a checked answer (the held-out sums stay out)
  eval          items the model is not trained on in that form: a new question wording for every capital, sums held out of all
                training data, calculator calls on new expressions, and agent tasks

Only well-known facts (a country's capital) and arithmetic are used. Tiny Epode checks that the pipeline fits together; the model is
far too small to be useful, and the held-out sums measure little more than chance.
"""
import json
import random

CAPITALS = [("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Portugal", "Lisbon"), ("Greece", "Athens"),
            ("Poland", "Warsaw"), ("Austria", "Vienna"), ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Finland", "Helsinki"), ("Denmark", "Copenhagen"),
            ("Ireland", "Dublin"), ("Hungary", "Budapest"), ("Egypt", "Cairo"), ("Kenya", "Nairobi"), ("Ghana", "Accra"), ("Peru", "Lima"),
            ("Chile", "Santiago"), ("Cuba", "Havana"), ("Canada", "Ottawa"), ("Mexico", "Mexico City"), ("Japan", "Tokyo"), ("China", "Beijing"),
            ("India", "New Delhi"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Nepal", "Kathmandu"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
            ("Russia", "Moscow"), ("Ukraine", "Kyiv"), ("Turkey", "Ankara"), ("Australia", "Canberra"), ("Argentina", "Buenos Aires"),
            ("Brazil", "Brasilia"), ("Colombia", "Bogota"), ("Morocco", "Rabat"), ("Belgium", "Brussels"), ("Switzerland", "Bern")]
NAMES = ["Ana", "Ben", "Chen", "Dara", "Eli", "Fatima", "Goran", "Hana", "Ivo", "Jun", "Kofi", "Lena", "Mira", "Noor", "Omar", "Pia"]
ANIMALS = ["cat", "dog", "fox", "owl", "horse", "goat", "rabbit", "duck"]
COLORS = ["red", "blue", "green", "grey", "white", "black", "brown", "yellow"]
PLACES = ["garden", "park", "kitchen", "field", "forest", "yard", "barn", "river"]
VERBS = ["sleep", "run", "play", "sit", "hide", "eat", "swim", "rest"]
THINGS = ["apples", "books", "stones", "shells", "cards", "pens", "cups", "coins"]

CALC_SYSTEM = "You can use a calculator. Use it for arithmetic, then give the answer."


def capital_reply(country, city):
    return f"The capital of {country} is {city}."


def sum_reply(a, b):
    return f"{a} plus {b} is {a + b}."


def calc_tools():
    from epode_agent import Toolbox, calculator
    return Toolbox([calculator]).schemas()


def call(expr):
    return {"name": "calculator", "arguments": {"expression": expr}}


def build(seed=0, n_stories=1000, n_copy=1500, capital_repeats=1, n_rl=64, max_term=29, held_out_sums=40, n_calc=600, n_eval_calls=20, n_agent=5):
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(max_term + 1) for b in range(max_term + 1)]
    rng.shuffle(pairs)
    held, seen_sums = sorted(pairs[:held_out_sums]), sorted(pairs[held_out_sums:])

    docs = []
    for country, city in CAPITALS:
        docs += [f"{city} is the capital of {country}. People in {country} call {city} their capital city.",
                 f"Question: What is the capital of {country}?\nAnswer: {city}.",
                 f"{country}: capital {city}."]
    for i in range(0, len(seen_sums), 12):
        docs.append(" ".join(sum_reply(a, b) for a, b in seen_sums[i:i + 12]))
    prods = [(a, b) for a in range(1, 13) for b in range(1, 13)]
    for i in range(0, len(prods), 12):
        docs.append(" ".join(f"{a} times {b} is {a * b}." for a, b in prods[i:i + 12]))
    for _ in range(n_copy):                                            # read a number from the text and repeat it (what the agent's last turn does)
        v = rng.randint(2, 9999); w = rng.choice(["The calculator says", "The result is", "The tool returned", "We get"])
        docs.append(f"{w} {v}. So the answer is {v}.")
    for _ in range(n_stories):
        n, a, c, p, v, t = (rng.choice(x) for x in (NAMES, ANIMALS, COLORS, PLACES, VERBS, THINGS))
        k, j = rng.randint(2, 9), rng.randint(1, 9)
        docs.append(f"{n} has a {c} {a}. The {a} likes to {v} in the {p}. One day {n} found {k} {t} near the {p} and gave {j} of them to a "
                    f"friend. Now {n} has {k - j if k > j else 0} {t} left, and the {a} is happy.")

    tools = calc_tools()
    asks = ["What is the capital of {c}?", "Tell me the capital of {c}.", "Name the capital city of {c}."]
    chats = []                                                         # (messages, tools) in the Epode chat layout
    for _ in range(capital_repeats):                                  # the facts are few; seen more often so the calculator rows do not crowd them out
        for country, city in CAPITALS:
            for q in asks:
                chats.append(([{"role": "user", "content": q.format(c=country)}, {"role": "assistant", "content": capital_reply(country, city)}], None))
    for a, b in seen_sums:
        chats.append(([{"role": "user", "content": f"What is {a} plus {b}?"}, {"role": "assistant", "content": sum_reply(a, b)}], None))
    used = set()
    for _ in range(n_calc):
        a, b = rng.randint(2, 99), rng.randint(2, 99); op = rng.choice("+*-")
        expr = f"{a}{op}{b}"; used.add(expr); val = str(eval(expr))     # noqa: S307 (two integers and one operator, generated here)
        q = rng.choice(["What is {e}?", "Compute {e}.", "Use the calculator: what is {e}?"]).format(e=expr)
        sys_msg = [{"role": "system", "content": CALC_SYSTEM}] if rng.random() < 0.5 else []
        chats.append((sys_msg + [{"role": "user", "content": q}, {"role": "assistant", "content": "", "tool_calls": [call(expr)]},
                                 {"role": "tool", "content": val}, {"role": "assistant", "content": f"The answer is {val}."}], tools))
    rng.shuffle(chats)
    cut = len(chats) // 3
    pretrain_chats, sft = chats[:cut], chats                           # a third of the conversations also appear in pretraining

    dpo = []
    for country, city in CAPITALS:
        good = capital_reply(country, city)
        dpo.append(dict(prompt=asks[0].format(c=country), chosen=good, rejected=" ".join([good] * 4)))
        other = CAPITALS[(CAPITALS.index((country, city)) + 7) % len(CAPITALS)][1]
        dpo.append(dict(prompt=asks[1].format(c=country), chosen=good, rejected=capital_reply(country, other)))

    def fresh_expr():
        while True:
            a, b = rng.randint(2, 99), rng.randint(2, 99); e = f"{a}*{b}"
            if e not in used: used.add(e); return e, str(a * b)
    ev = dict(
        capitals=[dict(id=f"cap{i}", question=f"Which city is the capital of {c}?", answer=city) for i, (c, city) in enumerate(CAPITALS)],
        sums=[dict(id=f"sum{i}", question=f"What is {a} plus {b}?", answer=str(a + b)) for i, (a, b) in enumerate(held)],
        calls=[dict(id=f"call{i}", question=f"What is {e}?", expression=e) for i, (e, _) in enumerate(fresh_expr() for _ in range(n_eval_calls))],
        agent=[dict(id=f"agent{i}", question=f"What is {e}?", answer=v) for i, (e, v) in enumerate(fresh_expr() for _ in range(n_agent))],
    )
    rl = [dict(question=f"What is {a} plus {b}?", answer=str(a + b)) for a, b in rng.sample(seen_sums, n_rl)]     # GRPO prompts: seen sums only
    return dict(docs=docs, pretrain_chats=pretrain_chats, sft=sft, dpo=dpo, rl=rl, eval=ev, tools=tools)


def write(data, out):
    """Write the corpus files and return {name: (path, rows)}."""
    import os
    os.makedirs(out, exist_ok=True); files = {}
    for name, rows in (("pretrain_text", [{"text": d} for d in data["docs"]]),
                       ("pretrain_chat", [{"messages": m, "tools": t} for m, t in data["pretrain_chats"]]),
                       ("sft", [{"messages": m, "tools": t} for m, t in data["sft"]]),
                       ("dpo", data["dpo"]), ("rl", data["rl"]), ("eval", [dict(task=k, **it) for k, v in data["eval"].items() for it in v])):
        p = os.path.join(out, f"{name}.jsonl")
        with open(p, "w") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        files[name] = (p, len(rows))
    return files
