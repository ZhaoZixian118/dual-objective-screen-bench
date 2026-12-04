#!/usr/bin/env python3
"""Build the 29 new BibTeX entries from Crossref, in the references.bib style.

Manual overrides handle the two conference papers, the ACM proceedings entry,
online-first years, and article numbers that Crossref leaves empty.  The output
is written to manuscript/tex/refs_add_generated.bib for review before merging.
"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

CACHE_PATH = "/tmp/crossref_cache_29.json"
_cache = json.load(open(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}

DOIS = {
    "meier2021": "10.1101/2021.07.09.450648",
    "cormack2009": "10.1145/1571941.1572114",
    "deb2002": "10.1109/4235.996017",
    "zitzler1999": "10.1109/4235.797969",
    "webb2023": "10.1111/caje.12661",
    "kruschke2018": "10.1177/2515245918771304",
    "saprot2024": "10.1101/2023.10.01.560349",
    "ribeiro2018": "10.1093/nar/gkx1012",
    "amorosi2021": "10.1016/j.ajhg.2021.07.001",
    "chiasson2020": "10.7554/eLife.58026",
    "suiter2020": "10.1073/pnas.1915680117",
    "mighell2018": "10.1016/j.ajhg.2018.03.018",
    "gersing2023": "10.1186/s13059-023-02935-8",
    "gersing2024": "10.1186/s13059-024-03238-2",
    "geck2026": "10.1186/s13059-026-04105-y",
    "yang2019": "10.1038/s41592-019-0496-6",
    "biswas2021": "10.1038/s41592-021-01100-y",
    "wittmann2021": "10.1016/j.cels.2021.07.008",
    "hie2024": "10.1038/s41587-023-01763-2",
    "cagiada2023": "10.1038/s41467-023-39909-0",
    "tsuboyama2023": "10.1038/s41586-023-06328-6",
    "hsu2022": "10.1038/s41587-021-01146-5",
    "liluo2025": "10.1038/s41467-025-67609-4",
    "levchenko2000": "10.1073/pnas.97.11.5818",
    "kortum2004": "10.1128/MCB.24.10.4407-4416.2004",
    "tokuriki2007": "10.1016/j.jmb.2007.03.069",
    "cagiada2021": "10.1093/molbev/msab095",
    "rutherford1998": "10.1038/24550",
    "taipale2012": "10.1016/j.cell.2012.06.047",
}

JOURNALS = {
    "Proceedings of the National Academy of Sciences": "Proc. Natl. Acad. Sci. U.S.A.",
    "Nature Communications": "Nat. Commun.",
    "Genome Biology": "Genome Biol.",
    "eLife": "eLife",
    "The American Journal of Human Genetics": "Am. J. Hum. Genet.",
    "Nucleic Acids Research": "Nucleic Acids Res.",
    "Nature Methods": "Nat. Methods",
    "Nature Biotechnology": "Nat. Biotechnol.",
    "Cell Systems": "Cell Syst.",
    "Nature": "Nature",
    "Journal of Molecular Biology": "J. Mol. Biol.",
    "Molecular Biology and Evolution": "Mol. Biol. Evol.",
    "Cell": "Cell",
    "Molecular and Cellular Biology": "Mol. Cell. Biol.",
    "Canadian Journal of Economics/Revue canadienne d'économique": "Can. J. Econ.",
    "Advances in Methods and Practices in Psychological Science": "Adv. Methods Pract. Psychol. Sci.",
    "IEEE Transactions on Evolutionary Computation": "IEEE Trans. Evol. Comput.",
}

# key -> (year, volume, pages) overrides where Crossref is online-first / empty
OVERRIDES = {
    "ribeiro2018": (2018, "46", "D618--D623"),
    "hie2024": (2024, "42", "275--283"),
    "liluo2025": (2025, "17", "891"),
    "gersing2023": (2023, "24", "97"),
    "gersing2024": (2024, "25", "98"),
    "geck2026": (2026, "27", "249"),
    "cagiada2023": (2023, "14", "4175"),
    "chiasson2020": (2020, "9", "e58026"),
}

MANUAL = {
    "meier2021": """@inproceedings{meier2021,
  author    = {Meier, J. and Rao, R. and Verkuil, R. and Liu, J. and Sercu, T. and Rives, A.},
  title     = {Language models enable zero-shot prediction of the effects of mutations on protein function},
  booktitle = {Advances in Neural Information Processing Systems 34},
  year      = {2021},
  pages     = {29287--29303},
  publisher = {Curran Associates, Inc.},
  address   = {Red Hook, NY, USA}
}""",
    "saprot2024": """@inproceedings{saprot2024,
  author    = {Su, J. and Han, C. and Zhou, Y. and Shan, J. and Zhou, X. and Yuan, F.},
  title     = {{SaProt}: Protein Language Modeling with Structure-aware Vocabulary},
  booktitle = {The Twelfth International Conference on Learning Representations (ICLR 2024)},
  year      = {2024},
  address   = {Vienna, Austria}
}""",
    "cormack2009": """@inproceedings{cormack2009,
  author    = {Cormack, G. V. and Clarke, C. L. A. and Buettcher, S.},
  title     = {Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods},
  booktitle = {Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year      = {2009},
  pages     = {758--759},
  publisher = {ACM},
  address   = {New York, NY, USA},
  doi       = {10.1145/1571941.1572114}
}""",
}

UA = "ScreenBenchRefCheck/1.0"


def initials(given: str) -> str:
    parts = re.split(r"[\s\-]+", given.strip())
    return " ".join(p[0].upper() + "." for p in parts if p)


def fetch(doi: str) -> dict:
    if doi in _cache:
        return _cache[doi]
    url = (
        "https://api.crossref.org/works/"
        + urllib.parse.quote(doi)
        + "?mailto=anonymous@example.org"
    )
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    last = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                msg = json.load(resp)["message"]
            _cache[doi] = msg
            json.dump(_cache, open(CACHE_PATH, "w"))
            return msg
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 503):
                raise
            wait = int(exc.headers.get("Retry-After") or 5)
            time.sleep(min(60, wait * (attempt + 1)))
    raise RuntimeError(f"Crossref kept throttling {doi}") from last


def clean_title(t: str) -> str:
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.replace("&", r"\&").replace("%", r"\%")


def authors(msg: dict) -> str:
    names = []
    for a in msg.get("author", []):
        fam = a.get("family", "").strip()
        giv = a.get("given", "").strip()
        if not fam:
            continue
        names.append(f"{fam}, {initials(giv)}" if giv else fam)
    if len(names) > 10:
        names = names[:10] + ["others"]
    return " and ".join(names)


def main() -> None:
    out = []
    for key, doi in DOIS.items():
        if key in MANUAL:
            out.append(MANUAL[key])
            continue
        msg = fetch(doi)
        title = clean_title((msg.get("title") or [""])[0])
        cont = (msg.get("container-title") or [""])[0]
        journal = JOURNALS.get(cont, cont)
        year = msg.get("issued", {}).get("date-parts", [[None]])[0][0]
        vol = msg.get("volume", "")
        pages = msg.get("page", "")
        if key in OVERRIDES:
            year, vol, pages = OVERRIDES[key]
        pages = pages.replace("-", "--")
        fields = [
            ("author", authors(msg)),
            ("title", title),
            ("journal", journal),
            ("year", str(year)),
            ("volume", str(vol)),
            ("pages", pages),
            ("doi", doi),
        ]
        body = ",\n".join(
            f"  {k:<9} = {{{v}}}" for k, v in fields if v
        )
        out.append(f"@article{{{key},\n{body}\n}}")
        time.sleep(1.5)
    text = "\n\n".join(out) + "\n"
    open("manuscript/tex/refs_add_generated.bib", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
