# Release

Tools that turn a training checkpoint into a release: Hugging Face model code ([`epode_hf/`](epode_hf)), export and parity checks
against the training model ([`export_release.py`](export_release.py), [`parity_release.py`](parity_release.py)), packaging
([`build_pkg.py`](build_pkg.py)), model cards and their charts ([`make_cards.py`](make_cards.py), [`hf_charts.py`](hf_charts.py),
[`cards/`](cards)), the organisation page ([`make_org.py`](make_org.py)) and overlap checks for released scores
([`he_overlap.py`](he_overlap.py), [`ceval_rotation.py`](ceval_rotation.py)).
