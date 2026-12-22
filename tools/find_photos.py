#!/usr/bin/env python3
"""Search NASA, the Library of Congress and Wikimedia Commons for reusable photos.

    python3 tools/find_photos.py "Gemini 7 rendezvous" ["another query" ...]

Prints one JSON line per photo with a clear public-domain style rights statement:
{"source", "title", "date", "rights", "page", "image", "width", "height"}. Items
whose rights are not stated clearly are left out. The search cannot tell whether a
photo shows a recognizable person or logo: look at it before using it. A source that
is down or rate limited is reported on stderr and skipped, never hammered.
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "history-video-tool/1.0"}


def get(url, **params):
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params), headers=UA)
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)


def nasa(q):
    for i in get("https://images-api.nasa.gov/search", q=q, media_type="image")["collection"]["items"][:8]:
        d = i["data"][0]
        text = (d.get("description") or "") + json.dumps(d.get("photographer") or "")
        if re.search(r"copyright|©|courtesy|\(c\)", text, re.I):
            continue
        files = get(i["href"].replace("http://", "https://").replace(" ", "%20"))
        pick = [f for f in files if re.search(r"~(orig|large)\.(jpe?g|png)$", f, re.I)]
        if pick:
            big = sorted(pick, key=lambda f: "~large" not in f)[0]
            yield dict(title=d["title"], date=d.get("date_created", "")[:10], rights="NASA media, normally not copyrighted (check the page for a third-party credit)",
                       page=f"https://images.nasa.gov/details/{urllib.parse.quote(d['nasa_id'])}",
                       image=big.replace("http://", "https://").replace(" ", "%20"))


def loc(q):
    for r in get("https://www.loc.gov/photos/", q=q, fo="json", c=8).get("results", []):
        rights = str((r.get("item") or {}).get("rights_advisory") or "")
        urls = [u for u in r.get("image_url") or [] if ".jpg" in u]
        if "No known restrictions" in rights and urls:
            size = re.search(r"h=(\d+)&w=(\d+)", urls[-1])
            yield dict(title=r["title"], date=str(r.get("date") or ""), rights="No known restrictions on publication",
                       page=r["id"].replace("http://", "https://"), image=urls[-1].split("#")[0],
                       width=int(size[2]) if size else None, height=int(size[1]) if size else None)


def commons(q):
    d = get("https://commons.wikimedia.org/w/api.php", action="query", generator="search", gsrsearch=q,
            gsrnamespace=6, gsrlimit=8, prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=1920,
            format="json")
    for p in d.get("query", {}).get("pages", {}).values():
        i = p["imageinfo"][0]
        lic = i["extmetadata"].get("LicenseShortName", {}).get("value", "")
        if i["mime"] in ("image/jpeg", "image/png") and re.match(r"public domain|pd|cc0", lic, re.I):
            yield dict(title=p["title"], rights=lic, page=i["descriptionurl"], image=i.get("thumburl") or i["url"],
                       width=i["width"], height=i["height"],
                       date=re.sub("<[^>]+>", "", i["extmetadata"].get("DateTimeOriginal", {}).get("value", ""))[:40])


def main():
    skip = set()
    for q in sys.argv[1:]:
        for f in (nasa, loc, commons):
            if f in skip:
                continue
            try:
                for hit in f(q):
                    print(json.dumps({"query": q, "source": f.__name__, **hit}, ensure_ascii=False), flush=True)
            except Exception as e:
                skip.add(f)
                print(f"{f.__name__} skipped: {str(e)[:150]}", file=sys.stderr)
            time.sleep(1)


if __name__ == "__main__":
    main()
