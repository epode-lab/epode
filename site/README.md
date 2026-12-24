# Documentation site (sources)

[`build.py`](build.py) collects the Epode documentation into one MkDocs site. It takes:

- from this repository: the README, Tiny Epode, the specifications, the roadmap, the model and data cards, the technical report
  and the experiment index;
- the READMEs of the other repositories, when their checkouts sit next to this one.

Links between collected pages point to each other, images are copied, and any other link points to the file on GitHub. The
results page is generated from the experiment records and, with `--tiny-run`, from a Tiny Epode run. No result table on it is
typed by hand.

```bash
pip install "mkdocs>=1.6,<2"
python site/build.py --tiny-run tiny_run          # after make tiny; without --tiny-run the page has the records only
python -m mkdocs build --strict -f site/build/mkdocs.yml
python -m mkdocs serve -f site/build/mkdocs.yml   # http://127.0.0.1:8000
```

The integration workflow of [epode-lab/.github](https://github.com/epode-lab/.github) builds the site strictly on every push and
keeps the HTML as a CI artifact. It is not deployed: publishing it on GitHub Pages is a separate decision (roadmap item P1).

The README's main result tables are still typed. They become generated once each row has its experiment record (R4), so P1 is
not met yet.
