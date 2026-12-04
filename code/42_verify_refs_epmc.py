#!/usr/bin/env python3
"""Europe PMC cross-check for the proposed references (volume/issue/pages/year)."""
import json
import time
import urllib.parse
import urllib.request

from importlib.machinery import SourceFileLoader

DOIS = SourceFileLoader(
    "refs", "code/41_verify_refs.py"
).load_module().DOIS

BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def main() -> None:
    for key, doi in DOIS.items():
        q = urllib.parse.quote(f'DOI:"{doi}"')
        url = f"{BASE}?query={q}&format=json&resultType=core&pageSize=1"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = json.load(resp)
            hits = data.get("resultList", {}).get("result", [])
            if not hits:
                print(f"{key}\tNO_HIT\t{doi}")
                continue
            r = hits[0]
            ji = r.get("journalInfo", {})
            print(
                f"{key}\t{r.get('pmid','')}\t{ji.get('yearOfPublication','')}"
                f"\t{ji.get('journal',{}).get('medlineAbbreviation','')}"
                f"\t{ji.get('volume','')}\t{ji.get('issue','')}"
                f"\t{r.get('pageInfo','')}\t{r.get('title','')[:80]}"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"{key}\tERROR\t{exc}")
        time.sleep(0.3)


if __name__ == "__main__":
    main()
