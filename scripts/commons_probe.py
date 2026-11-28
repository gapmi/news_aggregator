from __future__ import annotations

import argparse
import html
import re
import sys

import httpx

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "AggregatorNewsBot/0.1 (https://aggregator-news.com) httpx"
ALLOWED = re.compile(r"^(public domain|pd[ -]|cc0|cc[ -]by[ -]\d)", re.IGNORECASE)


def strip_tags(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", value or ""))).strip()


def search(client: httpx.Client, query: str, limit: int) -> list[dict]:
    response = client.get(API, params={
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1600,
        "iiextmetadatafilter": "LicenseShortName|Artist|UsageTerms",
    })
    response.raise_for_status()
    pages = (response.json().get("query") or {}).get("pages") or {}
    rows = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        license_name = strip_tags((meta.get("LicenseShortName") or {}).get("value", ""))
        rows.append({
            "title": page.get("title", ""),
            "width": info.get("width") or 0,
            "height": info.get("height") or 0,
            "license": license_name,
            "allowed": bool(ALLOWED.match(license_name)),
            "artist": strip_tags((meta.get("Artist") or {}).get("value", ""))[:60],
            "page": info.get("descriptionurl", ""),
        })
    rows.sort(key=lambda r: (not r["allowed"], -(r["width"] * r["height"])))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="List Wikimedia Commons image candidates (no downloads).")
    parser.add_argument("queries", nargs="+")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--allowed-only", action="store_true")
    args = parser.parse_args()

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30.0) as client:
        for query in args.queries:
            print(f"\n=== {query} ===")
            try:
                rows = search(client, query, args.limit)
            except httpx.HTTPError as exc:
                print(f"request failed: {exc}", file=sys.stderr)
                continue
            shown = 0
            for row in rows:
                if args.allowed_only and not row["allowed"]:
                    continue
                shown += 1
                mark = "OK " if row["allowed"] else "no "
                print(f"{mark} {row['width']}x{row['height']:<5} {row['license'][:22]:<22} "
                      f"{row['title'][:70]} | {row['artist']} | {row['page']}")
            print(f"({shown} shown, {len(rows)} found)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
