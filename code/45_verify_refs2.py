#!/usr/bin/env python3
"""Crossref check for the 17 references proposed in the second expansion."""
import json
import os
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
    "nelsen2006": "10.1007/0-387-28678-0",
    "hong2013": "10.1016/j.csda.2012.10.006",
    "schuirmann1987": "10.1007/BF01068419",
}
CACHE = "/tmp/crossref_cache_29.json"
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
UA = "ScreenBenchRefCheck/1.0 (mailto:anonymous@example.org)"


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


for key, doi in DOIS.items():
    try:
        m = fetch(doi)
        title = (m.get("title") or [""])[0]
        cont = (m.get("container-title") or [""])[0]
        year = m.get("issued", {}).get("date-parts", [[None]])[0][0]
        print(f"{key}\t{year}\t{cont}\t{m.get('volume','')}\t{m.get('page','')}\t{title[:90]}")
    except Exception as exc:  # noqa: BLE001
        print(f"{key}\tERROR\t{exc}")
    time.sleep(1.2)
