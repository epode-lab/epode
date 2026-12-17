"""Classify the free-text licence strings found in data-source registries.

Registries collect licences as written on dataset cards: "odc-by", "cc-by-sa-3.0 / gfdl", "apache-2.0 (Ultra-FineWeb
card)", "NVIDIA Data Agreement for Model Training (gated)", "CC (common-pile libretexts)". ``classify_license`` maps such
a string to

    spdx        the SPDX identifiers it names (https://spdx.org/licenses/), possibly several
    family      the most restrictive family among them:
                public_domain < permissive < attribution < share_alike < non_commercial,
                plus custom (a provider agreement that must be read), per_item (the licence varies per record) and unknown
    commercial  "yes", "no" or "check"
    unresolved  the string itself says it is not settled ("to confirm", "?", "TBD")

The classification is deliberately conservative: anything it does not recognise is "unknown" and "check".
It is an aid for review, not legal advice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

ORDER = ["public_domain", "permissive", "attribution", "share_alike", "non_commercial", "per_item", "custom", "unknown"]

# (pattern, SPDX id, family). Order matters only for readability; every match is collected.
_KNOWN: List[Tuple[str, str, str]] = [
    (r"\bcc0\b|cc0-1\.0", "CC0-1.0", "public_domain"),
    (r"public[ -]domain", "LicenseRef-public-domain", "public_domain"),
    (r"\bpddl\b", "PDDL-1.0", "public_domain"),
    (r"apache[- ]?(?:license[- ]?)?(?:2(?:\.0)?)?\b", "Apache-2.0", "permissive"),
    (r"\bmit\b", "MIT", "permissive"),
    (r"\bbsd[- ]?3", "BSD-3-Clause", "permissive"),
    (r"\bbsd[- ]?2", "BSD-2-Clause", "permissive"),
    (r"\bodc[- ]?by\b", "ODC-By-1.0", "attribution"),
    (r"\bcc[- ]?by[- ]?4(?:\.0)?\b(?![- ]?(?:sa|nc|nd))|\bcc[- ]?by[- ]?4\.0\b(?![- ]?(?:sa|nc|nd))", "CC-BY-4.0", "attribution"),
    (r"\bcc[- ]?by[- ]?3(?:\.0)?\b(?![- ]?(?:sa|nc|nd))", "CC-BY-3.0", "attribution"),
    (r"\bcc[- ]?by[- ]?sa[- ]?4(?:\.0)?\b", "CC-BY-SA-4.0", "share_alike"),
    (r"\bcc[- ]?by[- ]?sa[- ]?3(?:\.0)?\b", "CC-BY-SA-3.0", "share_alike"),
    (r"\bcc[- ]?by[- ]?sa\b(?![- ]?\d)", "LicenseRef-CC-BY-SA", "share_alike"),
    (r"\bgfdl\b|gnu free documentation", "GFDL-1.3-or-later", "share_alike"),
    (r"\bodbl\b", "ODbL-1.0", "share_alike"),
    (r"\bcc[- ]?by[- ]?nc[- ]?sa\b", "LicenseRef-CC-BY-NC-SA", "non_commercial"),
    (r"\bcc[- ]?by[- ]?nc\b(?![- ]?sa)", "LicenseRef-CC-BY-NC", "non_commercial"),
    (r"non[- ]?commercial|research[- ]only", "LicenseRef-non-commercial", "non_commercial"),
    (r"\bllama ?[23](?:\.\d)? (?:community )?licen[cs]e", "LicenseRef-Llama-community", "custom"),
]
_CUSTOM = re.compile(r"agreement|terms of use|\btou\b|terms\b|user agreement|community licen[cs]e|data licen[cs]e|gated", re.I)
_PER_ITEM = re.compile(r"per[- ](?:file|paper|item|record|subset|document)|open licen[cs]es per|varies", re.I)
_UNRESOLVED = re.compile(r"to confirm|\btbd\b|\?|unclear|unknown", re.I)
_BARE_CC = re.compile(r"^\s*cc\b(?![- ]?(?:by|0))", re.I)


@dataclass(frozen=True)
class LicenseInfo:
    text: str
    spdx: Tuple[str, ...]
    family: str
    commercial: str                   # "yes", "no" or "check"
    unresolved: bool
    notes: Tuple[str, ...] = field(default_factory=tuple)


def classify_license(text: str) -> LicenseInfo:
    t = (text or "").strip()
    low = t.lower()
    notes: List[str] = []
    if not t:
        return LicenseInfo(t, (), "unknown", "check", True, ("no licence given",))
    spdx: List[str] = []
    families: List[str] = []
    for pat, sid, fam in _KNOWN:
        if re.search(pat, low) and sid not in spdx:
            spdx.append(sid)
            families.append(fam)
    if "CC-BY-SA-4.0" in spdx or "CC-BY-SA-3.0" in spdx:     # the generic SA pattern adds nothing when a version is named
        drop = [i for i, s in enumerate(spdx) if s == "LicenseRef-CC-BY-SA"]
        for i in reversed(drop):
            del spdx[i], families[i]
    if _PER_ITEM.search(low):
        families.append("per_item")
        notes.append("licence varies per record: keep the per-record licence field and filter on it")
    if _CUSTOM.search(low):
        families.append("custom")
        notes.append("provider agreement or terms of use: read them for training and redistribution conditions")
    if _BARE_CC.search(low) and not spdx:
        families.append("unknown")
        notes.append("'CC' without the variant: could be anything from CC0 to CC BY-NC-ND")
    if not families:
        families.append("unknown")
    family = max(families, key=ORDER.index)
    unresolved = bool(_UNRESOLVED.search(low))
    if unresolved:
        notes.append("marked as not settled")
    if family == "non_commercial":
        commercial = "no"
    elif family in ("public_domain", "permissive", "attribution", "share_alike") and not unresolved:
        commercial = "yes"
    else:
        commercial = "check"
    if family == "share_alike":
        notes.append("share-alike: redistributed derivatives of the data itself must keep the licence")
    if family in ("attribution", "share_alike"):
        notes.append("attribution required when the data is redistributed")
    return LicenseInfo(t, tuple(spdx), family, commercial, unresolved, tuple(notes))
