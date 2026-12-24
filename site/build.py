#!/usr/bin/env python3
"""build.py [--tiny-run DIR] [--out site/build]: the sources of the Epode documentation site, for MkDocs.

It collects the pages from this repository (README, Tiny Epode, specifications, roadmap, model and data cards, technical report,
experiment index) and from the other repositories when their checkouts sit next to this one (epode-eval, epode-inference,
epode-agent, epode-posttraining). Links are rewritten: a link to another collected page points to that page, a link to an image is
copied with it, and any other link to a file of a repository points to that file on GitHub. Results pages are generated:

  results.md   tables written from the experiment records in experiments/ and, with --tiny-run, from a Tiny Epode run (its
               summary.json, evaluation report and records); nothing in them is typed by hand

Then `mkdocs build --strict -f site/build/mkdocs.yml` writes the HTML into site/build/html. CI builds the site on every push; it is
not deployed (publishing it on GitHub Pages is a separate decision).
"""
import argparse
import glob
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SIBLINGS = os.path.dirname(ROOT)
GH = "https://github.com/epode-lab"
IMAGE = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")

# (repository, path in it, page on the site, title in the navigation); a missing source is left out.
PAGES = [("epode", "README.md", "index.md", "Epode"),
         ("epode", "tiny/README.md", "tiny.md", "Tiny Epode (quick start)"),
         ("epode", "docs/ROADMAP.md", "roadmap.md", "Roadmap"),
         ("epode", "specs/README.md", "specs/index.md", "Specifications"),
         ("epode", "specs/checkpoint.md", "specs/checkpoint.md", "Checkpoint"),
         ("epode", "specs/inference-api.md", "specs/inference-api.md", "Inference API"),
         ("epode", "specs/evaluation-result.md", "specs/evaluation-result.md", "Evaluation result"),
         ("epode", "specs/experiment-record.md", "specs/experiment-record.md", "Experiment record"),
         ("epode", "specs/result-classes.md", "specs/result-classes.md", "Result classes"),
         ("epode", "specs/development.md", "specs/development.md", "Development"),
         ("epode", "specs/threat-model.md", "specs/threat-model.md", "Threat model"),
         ("epode", "experiments/README.md", "experiments.md", "Experiment records"),
         ("epode", "docs/Epode_Technical_Report.md", "report.md", "Technical report"),
         ("epode", "docs/POSTTRAINING_RESULTS.md", "posttraining-results.md", "Post-training results"),
         ("epode", "docs/DATA_CARD_Odyssey.md", "cards/data-odyssey.md", "Data card: Odyssey"),
         ("epode-eval", "README.md", "repos/eval.md", "epode-eval"),
         ("epode-eval", "docs/PROTOCOLS.md", "repos/eval-protocols.md", "epode-eval protocols"),
         ("epode-inference", "README.md", "repos/inference.md", "epode-inference"),
         ("epode-inference", "BENCHMARKS.md", "repos/inference-benchmarks.md", "epode-inference benchmarks"),
         ("epode-agent", "README.md", "repos/agent.md", "epode-agent"),
         ("epode-posttraining", "README.md", "repos/posttraining.md", "epode-posttraining")]
for _card in sorted(glob.glob(os.path.join(ROOT, "docs", "MODEL_CARD_*.md"))):
    _name = os.path.basename(_card)[len("MODEL_CARD_"):-3]
    PAGES.append(("epode", f"docs/{os.path.basename(_card)}", f"cards/{_name.lower()}.md", f"Model card: {_name}"))


def repo_dir(repo):
    return ROOT if repo == "epode" else os.path.join(SIBLINGS, repo)


def rewrite(text, repo, src, page, pages, out):
    """Rewrite the relative links of one page (Markdown links, images and HTML src/href attributes)."""
    src_dir = os.path.dirname(src)

    def target(link):
        if re.match(r"^[a-z]+:|^#|^/", link):
            return link
        path, _, frag = link.partition("#")
        if not path:
            return link
        rel = os.path.normpath(os.path.join(src_dir, path)).replace(os.sep, "/")
        if rel.startswith(".."):                                   # outside the repository: leave it
            return link
        if (repo, rel) in pages:
            dest = pages[(repo, rel)]
            return os.path.relpath(dest, os.path.dirname(page)).replace(os.sep, "/") + (f"#{frag}" if frag else "")
        full = os.path.join(repo_dir(repo), rel)
        if rel.lower().endswith(IMAGE) and os.path.isfile(full):
            dest = f"assets/{repo}/{rel}"
            os.makedirs(os.path.dirname(os.path.join(out, dest)), exist_ok=True)
            shutil.copy(full, os.path.join(out, dest))
            return os.path.relpath(dest, os.path.dirname(page)).replace(os.sep, "/")
        kind = "tree" if os.path.isdir(full) else "blob"
        return f"{GH}/{repo}/{kind}/main/{rel}" + (f"#{frag}" if frag else "")

    text = re.sub(r"(\]\()([^)\s]+)(\))", lambda m: m.group(1) + target(m.group(2)) + m.group(3), text)     # links and images, nested too
    text = re.sub(r'((?:src|href)=")([^"]+)(")', lambda m: m.group(1) + target(m.group(2)) + m.group(3), text)
    return text


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def results_page(tiny_run):
    parts = ["# Results", "",
             "Every table on this page is written by `site/build.py` from experiment records and evaluation reports; none is typed.",
             "Each value carries its [result class](specs/result-classes.md).", ""]
    recs = []
    for p in sorted(glob.glob(os.path.join(ROOT, "experiments", "**", "*.json"), recursive=True)):
        recs.append(json.load(open(p)))
    if tiny_run:
        recs += [json.load(open(p)) for p in sorted(glob.glob(os.path.join(tiny_run, "experiments", "*.json")))]
    rows = [(r["id"], r["kind"], x["metric"], x["value"], x.get("n", ""), x["class"], (r.get("code") or {}).get("commit", "")[:10])
            for r in recs for x in (r.get("outputs") or {}).get("results", [])]
    parts += ["## From the experiment records", ""]
    parts.append(table(["Record", "Kind", "Metric", "Value", "Items", "Class", "Commit"], rows) if rows else
                 "No records yet. The rows of the README's main tables still lack theirs (see [Experiment records](experiments.md)).")
    if tiny_run:
        s = json.load(open(os.path.join(tiny_run, "summary.json")))
        rep = json.load(open(os.path.join(tiny_run, "eval", "scores.json")))
        parts += ["", "## Tiny Epode: the run of this build", "",
                  "A [Tiny Epode](tiny.md) run: a check of the pipeline, not a capable model. Environment: "
                  f"{s['environment']['framework']}, {s['environment']['machine']}, {s['threads']} threads.", "",
                  table(["Task", "Items", "Outcomes", "Metrics"],
                        [(k, t["n"], ", ".join(f"{o} {n}" for o, n in t["outcomes"].items()),
                          ", ".join(f"{m} {v}" for m, v in t["metrics"].items() if isinstance(v, (int, float)) and not m.endswith(("_s", "_n"))))
                         for k, t in rep["tasks"].items()]), "",
                  table(["Checkpoint", "SHA-256 of the weights"], [(k, f"`{v}`") for k, v in s["weights"].items()])]
    return "\n".join(parts) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "build"))
    ap.add_argument("--tiny-run", default=None, help="a Tiny Epode output folder whose results go into results.md")
    a = ap.parse_args(argv)
    docs = os.path.join(a.out, "docs")
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    os.makedirs(docs)
    present = [(r, s, p, t) for r, s, p, t in PAGES if os.path.isfile(os.path.join(repo_dir(r), s))]
    pages = {(r, s): p for r, s, p, _ in present}
    for r, s, p, _ in present:
        text = open(os.path.join(repo_dir(r), s), encoding="utf-8").read()
        os.makedirs(os.path.dirname(os.path.join(docs, p)) or docs, exist_ok=True)
        open(os.path.join(docs, p), "w", encoding="utf-8").write(rewrite(text, r, s, p, pages, docs))
    open(os.path.join(docs, "results.md"), "w", encoding="utf-8").write(results_page(a.tiny_run))
    nav = [{"Epode": "index.md"}, {"Tiny Epode (quick start)": "tiny.md"}, {"Results": "results.md"}]
    groups = {"Specifications": "specs/", "Model and data cards": "cards/", "Repositories": "repos/"}
    for g, prefix in groups.items():
        nav.append({g: [{t: p} for _, _, p, t in present if p.startswith(prefix)]})
    nav += [{t: p} for _, _, p, t in present if not any(p.startswith(x) for x in groups.values()) and p not in ("index.md", "tiny.md")]
    cfg = dict(site_name="Epode", site_url="https://epode-lab.github.io/epode/", repo_url=f"{GH}/epode", docs_dir="docs",
               site_dir="html", theme={"name": "readthedocs"}, nav=nav, markdown_extensions=["tables", "toc", "fenced_code"],
               validation={"links": {"not_found": "warn", "absolute_links": "info", "unrecognized_links": "warn"}})
    with open(os.path.join(a.out, "mkdocs.yml"), "w") as f:
        json.dump(cfg, f, indent=1)                    # JSON is valid YAML
    missing = [f"{r}/{s}" for r, s, _, _ in PAGES if (r, s) not in pages]
    print(f"wrote {len(present) + 1} pages to {docs}" + (f"; left out (no checkout): {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
