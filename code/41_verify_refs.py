#!/usr/bin/env python3
"""Query Crossref for the 29 references proposed for the JCIM manuscript.

Prints one line per DOI: claimed key, year, container, volume, page, title,
first authors.  Used to catch wrong volumes/pages/years before the entries go
into references.bib.
"""
import json
import time
import urllib.parse
import urllib.request

DOIS = {
    # method / tool (8)
    "meier2021": "10.1101/2021.07.09.450648",
    "cormack2009": "10.1145/1571941.1572114",
    "deb2002": "10.1109/4235.996017",
    "zitzler1999": "10.1109/4235.797969",
    "webb2023": "10.1111/caje.12661",
    "kruschke2018": "10.1177/2515245918771304",
    "saprot2024": "10.1101/2023.10.01.560349",
    "ribeiro2018": "10.1093/nar/gkx1012",
    # Tier 1 source papers (7)
    "amorosi2021": "10.1016/j.ajhg.2021.07.001",
    "chiasson2020": "10.7554/eLife.58026",
    "suiter2020": "10.1073/pnas.1915680117",
    "mighell2018": "10.1016/j.ajhg.2018.03.018",
    "gersing2023": "10.1186/s13059-023-02935-8",
    "gersing2024": "10.1186/s13059-024-03238-2",
    "geck2026": "10.1186/s13059-026-04105-y",
    # low-N / zero-shot background (8)
    "yang2019": "10.1038/s41592-019-0496-6",
    "biswas2021": "10.1038/s41592-021-01100-y",
    "wittmann2021": "10.1016/j.cels.2021.07.008",
    "hie2024": "10.1038/s41587-023-01763-2",
    "cagiada2023": "10.1038/s41467-023-39909-0",
    "tsuboyama2023": "10.1038/s41586-023-06328-6",
    "hsu2022": "10.1038/s41587-021-01146-5",
    "liluo2025": "10.1038/s41467-025-67609-4",
    # mechanism context (6)
    "levchenko2000": "10.1073/pnas.97.11.5818",
    "kortum2004": "10.1128/MCB.24.10.4407-4416.2004",
    "tokuriki2007": "10.1016/j.jmb.2007.03.069",
    "cagiada2021": "10.1093/molbev/msab095",
    "rutherford1998": "10.1038/24550",
    "taipale2012": "10.1016/j.cell.2012.06.047",
}

UA = "ScreenBenchRefCheck/1.0"


def main() -> None:
    for key, doi in DOIS.items():
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                msg = json.load(resp)["message"]
            title = (msg.get("title") or [""])[0]
            cont = (msg.get("container-title") or [""])[0]
            year = msg.get("issued", {}).get("date-parts", [[None]])[0][0]
            vol = msg.get("volume", "")
            page = msg.get("page", "")
            auth = msg.get("author", [])
            names = "; ".join(
                f"{a.get('family','')} {a.get('given','')}".strip()
                for a in auth[:4]
            )
            print(f"{key}\t{doi}\t{year}\t{cont}\t{vol}\t{page}\t{title[:110]}\t{names}")
        except Exception as exc:  # noqa: BLE001
            print(f"{key}\t{doi}\tERROR\t{exc}")
        time.sleep(0.4)


if __name__ == "__main__":
    main()
