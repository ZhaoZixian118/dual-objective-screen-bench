#!/usr/bin/env python3
"""Build the 17 second-expansion BibTeX entries (Crossref + manual PMLR/book)."""
import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

DOIS = {
    "frazer2021": "10.1038/s41586-021-04043-8",
    "livesey2023": "10.15252/msb.202211474",
    "jumper2021": "10.1038/s41586-021-03819-2",
    "akdel2022": "10.1038/s41594-022-00849-w",
    "romero2013": "10.1073/pnas.1215251110",
    "wu2019": "10.1073/pnas.1901979116",
    "bloom2006": "10.1073/pnas.0510098103",
    "faure2022": "10.1038/s41586-022-04586-4",
    "fowler2014": "10.1038/nmeth.3027",
    "notin2024": "10.1038/s41587-024-02127-0",
    "pelletier1998": "10.1073/pnas.95.21.12141",
    "truchon2007": "10.1021/ci600426e",
    "hong2013": "10.1016/j.csda.2012.10.006",
    "schuirmann1987": "10.1007/BF01068419",
}
CACHE = "/tmp/crossref_cache_29.json"
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
UA = "ScreenBenchRefCheck/1.0"

JOURNALS = {
    "Nature": "Nature",
    "Molecular Systems Biology": "Mol. Syst. Biol.",
    "Nature Structural & Molecular Biology": "Nat. Struct. Mol. Biol.",
    "Proceedings of the National Academy of Sciences": "Proc. Natl. Acad. Sci. U.S.A.",
    "Nature Methods": "Nat. Methods",
    "Nature Biotechnology": "Nat. Biotechnol.",
    "Journal of Chemical Information and Modeling": "J. Chem. Inf. Model.",
    "Computational Statistics & Data Analysis": "Comput. Stat. Data Anal.",
    "Journal of Pharmacokinetics and Biopharmaceutics": "J. Pharmacokinet. Biopharm.",
}
OVERRIDES = {
    "livesey2023": (2023, "19", "e11474"),
    "romero2013": (2013, "110", "E193--E201"),
}
MANUAL = {
    "notin2022": """@inproceedings{notin2022,
  author    = {Notin, P. and Dias, M. and Frazer, J. and Marchena-Hurtado, J. and Gomez, A. N. and Marks, D. and Gal, Y.},
  title     = {Tranception: Protein Fitness Prediction with Autoregressive Transformers and Inference-time Retrieval},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {162},
  year      = {2022},
  pages     = {16990--17017},
  publisher = {PMLR}
}""",
    "hsu2022if": """@inproceedings{hsu2022if,
  author    = {Hsu, C. and Verkuil, R. and Liu, J. and Lin, Z. and Hie, B. and Sercu, T. and Lerer, A. and Rives, A.},
  title     = {Learning inverse folding from millions of predicted structures},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {162},
  year      = {2022},
  pages     = {8946--8970},
  publisher = {PMLR}
}""",
    "nelsen2006": """@book{nelsen2006,
  author    = {Nelsen, R. B.},
  title     = {An Introduction to Copulas},
  edition   = {2},
  series    = {Springer Series in Statistics},
  publisher = {Springer},
  address   = {New York},
  year      = {2006},
  doi       = {10.1007/0-387-28678-0}
}""",
}
KEYS = list(DOIS) + ["notin2022", "hsu2022if", "nelsen2006"]


def fetch(doi):
    if doi in cache:
        return cache[doi]
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi) + "?mailto=anonymous@example.org"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                m = json.load(r)["message"]
            cache[doi] = m
            json.dump(cache, open(CACHE, "w"))
            return m
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(doi)


def initials(given):
    return " ".join(p[0].upper() + "." for p in re.split(r"[\s\-]+", given.strip()) if p)


def authors(m):
    out = []
    for a in m.get("author", []):
        fam = a.get("family", "").strip()
        giv = a.get("given", "").strip()
        if not fam:
            continue
        out.append(f"{fam}, {initials(giv)}" if giv else fam)
    if len(out) > 10:
        out = out[:10] + ["others"]
    return " and ".join(out)


def clean_title(t):
    t = html.unescape(re.sub(r"<[^>]+>", "", t))
    t = re.sub(r"\s+", " ", t).strip()
    t = t.replace("&", r"\&").replace("%", r"\%")
    t = t.replace("“", "``").replace("”", "''")
    return t


entries = []
for key in KEYS:
    if key in MANUAL:
        entries.append(MANUAL[key])
        continue
    m = fetch(DOIS[key])
    year = m.get("issued", {}).get("date-parts", [[None]])[0][0]
    vol = m.get("volume", "")
    pages = (m.get("page", "") or "").replace("-", "--")
    if key in OVERRIDES:
        year, vol, pages = OVERRIDES[key]
    fields = [
        ("author", authors(m)),
        ("title", clean_title((m.get("title") or [""])[0])),
        ("journal", JOURNALS.get((m.get("container-title") or [""])[0], (m.get("container-title") or [""])[0])),
        ("year", str(year)),
        ("volume", vol),
        ("pages", pages),
        ("doi", DOIS[key]),
    ]
    body = ",\n".join(f"  {k:<9} = {{{v}}}" for k, v in fields if v)
    entries.append(f"@article{{{key},\n{body}\n}}")
    time.sleep(0.8)

open("manuscript/tex/refs2.bib", "w").write("\n\n".join(entries) + "\n")
print("\n\n".join(entries))
