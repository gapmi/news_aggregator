from __future__ import annotations

import csv
import html
import json
import logging
import math
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

log = logging.getLogger("curious_images")

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "AggregatorNewsBot/0.1 (https://aggregator-news.com) httpx"
ALLOWED_LICENSE = re.compile(r"^(public domain|pd[ -]|cc0|cc[ -]by[ -]\d)", re.IGNORECASE)
MIME_SUFFIX = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
DEFAULT_HOLD_SECONDS = 5
MIN_DOWNLOAD_BYTES = 10_000


def is_latin_text(text: str) -> bool:
    for char in text or "":
        if char.isalpha() and not unicodedata.name(char, "").startswith("LATIN"):
            return False
    return True


def assign_pool(pool_size: int, needs: list[int]) -> list[list[int]]:
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    plan: list[list[int]] = []
    cursor = 0
    for need in needs:
        count = min(max(need, 1), pool_size)
        plan.append([(cursor + offset) % pool_size for offset in range(count)])
        cursor = (cursor + max(need, 1)) % pool_size
    return plan


def vertical_hold_seconds() -> int:
    try:
        from scripts.render_news_video_v2 import VERTICAL_PHOTO_SECONDS
        return max(1, int(VERTICAL_PHOTO_SECONDS))
    except Exception:
        return DEFAULT_HOLD_SECONDS


def strip_tags(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", value or ""))).strip()


def normalise_title(name: str) -> str:
    name = name.strip().replace("_", " ")
    return name if name.lower().startswith("file:") else "File:" + name


def slug(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", re.sub(r"^File:", "", title)).strip("_")[:60]


def fetch_commons_items(client, titles: list[str], dest_dir: Path) -> list[dict[str, Any]]:
    wanted = [normalise_title(title) for title in titles]
    response = client.get(API, params={
        "action": "query",
        "format": "json",
        "titles": "|".join(wanted),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1600,
        "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist",
    })
    response.raise_for_status()
    pages = (response.json().get("query") or {}).get("pages") or {}
    by_title = {page.get("title"): page for page in pages.values()}

    items: list[dict[str, Any]] = []
    for index, title in enumerate(wanted, start=1):
        page = by_title.get(title)
        info = ((page or {}).get("imageinfo") or [None])[0]
        if not page or "missing" in page or not info:
            raise RuntimeError(f"Commons file not found: {title}")

        meta = info.get("extmetadata") or {}
        license_name = strip_tags((meta.get("LicenseShortName") or {}).get("value", ""))
        if not ALLOWED_LICENSE.match(license_name):
            raise RuntimeError(f"License not allowed for {title}: {license_name!r}")

        mime = info.get("thumbmime") or info.get("mime") or ""
        suffix = MIME_SUFFIX.get(mime)
        if suffix is None:
            raise RuntimeError(f"Unsupported image type for {title}: {mime!r}")

        url = info.get("thumburl") or info.get("url")
        path = dest_dir / f"{index:02d}_{slug(title)}{suffix}"
        with client.stream("GET", url) as stream:
            stream.raise_for_status()
            with path.open("wb") as file:
                for chunk in stream.iter_bytes():
                    file.write(chunk)
        if path.stat().st_size < MIN_DOWNLOAD_BYTES:
            raise RuntimeError(f"Downloaded file is too small: {title}")

        width = int(info.get("thumbwidth") or info.get("width") or 0)
        height = int(info.get("thumbheight") or info.get("height") or 0)
        if max(width, height) < 500:
            log.warning("Low resolution image: %s (%sx%s)", title, width, height)

        items.append({
            "pageid": page.get("pageid"),
            "title": title,
            "page": info.get("descriptionurl", ""),
            "download_url": url,
            "path": path,
            "width": width,
            "height": height,
            "license": license_name,
            "license_url": strip_tags((meta.get("LicenseUrl") or {}).get("value", "")),
            "artist": strip_tags((meta.get("Artist") or {}).get("value", ""))[:120],
        })
    return items


def build_credits(items: list[dict[str, Any]]) -> str:
    if not items:
        return ""
    lines = ["Images (cropped and zoomed for video), via Wikimedia Commons:"]
    for item in items:
        name = re.sub(r"\.[A-Za-z0-9]+$", "", re.sub(r"^File:", "", item["title"]))
        author = item["artist"] or "unknown author"
        license_part = item["license"] + (f" {item['license_url']}" if item["license_url"] else "")
        lines.append(f'- "{name}" by {author} ({license_part}) - {item["page"]}')
    return "\n".join(lines)


def apply_curated_images(
    *,
    assets_manifest_path: Path,
    audio_manifest_path: Path,
    commons_dir: Path,
    titles: list[str],
    use_article_images: bool,
) -> str:
    import httpx

    commons_dir.mkdir(parents=True, exist_ok=True)

    with assets_manifest_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not fieldnames:
        raise RuntimeError("Assets manifest has no header")

    base = {name: "" for name in fieldnames}
    run_id_value = next((row.get("run_id", "") for row in rows if row.get("run_id")), "")

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60.0, follow_redirects=True) as client:
        commons_items = fetch_commons_items(client, titles, commons_dir)

    pool: list[dict[str, Any]] = []
    for item in commons_items:
        row = dict(base)
        row.update({
            "run_id": run_id_value,
            "article_id": str(item["pageid"]),
            "article_title": item["title"],
            "article_url": item["page"],
            "source": "Wikimedia Commons",
            "asset_type": "image",
            "status": "ok",
            "asset_source": "wikimedia_commons",
            "asset_url": item["download_url"],
            "asset_path": str(item["path"]),
            "width": str(item["width"]),
            "height": str(item["height"]),
            "size_bytes": str(item["path"].stat().st_size),
        })
        pool.append({"row": row, "commons": item})

    if use_article_images:
        seen: set[str] = set()
        for row in rows:
            if row.get("status") != "ok" or row.get("asset_type") != "image":
                continue
            key = row.get("article_id") or row.get("asset_path", "")
            if key in seen or not Path(row.get("asset_path", "")).is_file():
                continue
            seen.add(key)
            pool.append({"row": dict(row), "commons": None})

    if not pool:
        raise RuntimeError("No images available after curation")

    audio = json.loads(audio_manifest_path.read_text(encoding="utf-8"))
    scenes = sorted(audio["scenes"], key=lambda scene: int(scene["scene_number"]))
    hold = vertical_hold_seconds()
    needs = [max(1, math.ceil(float(scene["actual_duration_seconds"]) / hold)) for scene in scenes]
    plan = assign_pool(len(pool), needs)

    shutil.copyfile(assets_manifest_path, assets_manifest_path.with_name("manifest_collected.csv"))

    with assets_manifest_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for scene, indexes in zip(scenes, plan):
            for rank, pool_index in enumerate(indexes, start=1):
                row = dict(pool[pool_index]["row"])
                row["scene_number"] = str(int(scene["scene_number"]))
                row["candidate_rank"] = str(rank)
                row["is_representative"] = "True" if rank == 1 else "False"
                writer.writerow(row)

    used = {index for indexes in plan for index in indexes}
    log.info("Curated images: pool=%s needs=%s plan=%s", len(pool), needs, plan)
    return build_credits([
        entry["commons"] for index, entry in enumerate(pool)
        if index in used and entry["commons"] is not None
    ])
