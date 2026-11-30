"""Reference photos for the pub decor (pub_decor.py), from Geograph's open search.

    python pub_refs.py [topic ...] [--per N]   (KnoxMap's Python)

Geograph's syndicator (api.geograph.org.uk/syndicator.php, JSON) for each topic's
search words; every Geograph photo is CC BY-SA 2.0, so all of these are `look`
only: measured (colours, heights, layout), never copied into a tile (fetch_refs.py's
rule). The full 640 px picture is the thumb's URL without its _120x120. Writes
reference/<topic>/<n>.jpg, sources.json (title, page, author, licence, date, use)
and contact.png (fetch_refs.contact). Reruns skip photos already got.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_refs as FR  # noqa: E402

API = "https://api.geograph.org.uk/syndicator.php"
PER = 5
TOPICS = {
    "pub_upmarket": ["coaching inn bar interior", "pub interior handpumps", "pub fireplace settle",
                     "pub bar back optics", "horse brasses pub", "coaching inn sign", "pub hanging baskets"],
    "pub_estate": ["estate pub", "flat roofed pub", "pub pool table", "estate pub housing estate 1960s",
                   "pub fruit machine", "pub dartboard", "closed estate pub"],
}


def search(words: str, n: int) -> list[dict]:
    url = API + "?" + urllib.parse.urlencode({"text": words, "format": "JSON", "perpage": 30})
    req = urllib.request.Request(url, headers={"User-Agent": FR.UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        items = json.load(r).get("items") or []
    out = []
    for it in items[:n]:
        out.append({"title": it.get("title"), "page": it.get("link"), "author": it.get("author"),
                    "licence": "CC BY-SA 2.0", "date": it.get("imageTaken"),
                    "image": (it.get("thumb") or "").replace("_120x120", ""), "search": words, "use": "look"})
    return out


def fetch(topic: str, per: int) -> None:
    folder = os.path.join(FR.REF, topic)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "sources.json")
    have = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    pages = {h["page"] for h in have}
    for words in TOPICS[topic]:
        try:
            finds = search(words, per)
        except Exception as e:
            print(f"  {topic}: '{words}' failed: {e}")
            continue
        for f in finds:
            if f["page"] in pages or not f["image"]:
                continue
            try:
                req = urllib.request.Request(f["image"], headers={"User-Agent": FR.UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    im = Image.open(io.BytesIO(r.read())).convert("RGB")
            except Exception:
                print(f"  {f['title']}: not downloaded")
                continue
            f["file"] = f"{len(have) + 1:03d}.jpg"
            im.save(os.path.join(folder, f["file"]), quality=88)
            have.append(f)
            pages.add(f["page"])
            json.dump(have, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            time.sleep(2.0)
        print(f"  {topic}: '{words}' -> {len(finds)}", flush=True)
        time.sleep(2.0)
    FR.contact(folder, have)


def main(argv) -> int:
    per = PER
    if "--per" in argv:
        k = argv.index("--per")
        per = int(argv[k + 1])
        del argv[k:k + 2]
    for topic in argv or list(TOPICS):
        print(topic)
        fetch(topic, per)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
