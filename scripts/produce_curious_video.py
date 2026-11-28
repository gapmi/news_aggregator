from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg2
import psycopg2.extras

from scripts.run_video_pipeline import (
    ARTIFACTS_ROOT,
    DEFAULT_MAX_ASSETS_PER_SCENE,
    get_conn,
    load_audio_duration,
    load_branding_duration,
    load_scene_count,
    release_lock,
    render_report_has_issue_date,
    run_command,
    try_acquire_lock,
    validate_final_video,
)
from scripts.curious_images import apply_curated_images, is_latin_text
from scripts.video_date import format_issue_date
from scripts.video_profiles import get_video_profile

log = logging.getLogger("produce_curious_video")

RUN_ID_OFFSET = 9_000_000
PROFILE_NAME = "news_vertical"
MAX_CANDIDATES_PER_SCENE = 3
NEUTRAL_VISUAL_PROMPT = (
    "Neutral editorial b-roll, no people, no text, no logos, no watermark"
)

CANDIDATE_FIELDS = [
    "scene_number", "topic_reference", "cluster_id", "run_id", "cluster_size",
    "representative_article_id", "representative_title", "candidate_rank",
    "is_representative", "article_id", "article_title", "article_url",
    "source", "published", "rss_description",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Produce one curious video (vertical, not uploaded).")
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--skip-render", action="store_true")
    return parser.parse_args()


def first_value(row: dict, *names: str) -> str:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return str(value)
    return ""


def claim_job(conn, job_id: int) -> dict[str, Any]:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            UPDATE curious_video_jobs
            SET status = 'producing', attempts = attempts + 1, error = NULL,
                started_at = NOW(), finished_at = NULL, updated_at = NOW()
            WHERE id = %s AND status IN ('script_ready', 'failed')
              AND script_json IS NOT NULL AND story_id IS NOT NULL
            RETURNING id, story_id, script_json
            """,
            (job_id,),
        )
        row = cur.fetchone()
        info = None
        if row is None:
            cur.execute(
                "SELECT status, script_json IS NOT NULL AS has_script "
                "FROM curious_video_jobs WHERE id = %s",
                (job_id,),
            )
            info = cur.fetchone()
    conn.commit()

    if row is None:
        raise RuntimeError(f"Job {job_id} cannot be claimed: {dict(info) if info else 'not found'}")
    return dict(row)


def set_job_run(conn, job_id: int, pipeline_run_id: int, artifact_dir: Path) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE curious_video_jobs SET artifact_dir = %s, "
            "updated_at = NOW() WHERE id = %s",
            (str(artifact_dir), job_id),
        )
    conn.commit()


def update_pipeline_meta(conn, *, pipeline_run_id: int, patch: dict[str, Any]) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE curious_video_jobs SET topic_json = topic_json || %s::jsonb, "
            "updated_at = NOW() WHERE id = %s",
            (json.dumps(patch), pipeline_run_id),
        )
    conn.commit()


def complete_pipeline_record(conn, *, pipeline_run_id: int, run_id: int, status: str,
                             error: str | None, patch: dict[str, Any]) -> None:
    update_pipeline_meta(
        conn,
        pipeline_run_id=pipeline_run_id,
        patch={**patch, "run_status": status, "run_error": error},
    )


def finish_job(conn, job_id: int, *, status: str, error: str | None, finished: bool) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE curious_video_jobs SET status = %s, error = %s, "
            "finished_at = CASE WHEN %s THEN NOW() ELSE NULL END, updated_at = NOW() "
            "WHERE id = %s",
            (status, error, finished, job_id),
        )
    conn.commit()


def load_story_articles(conn, story_id: int) -> list[dict[str, Any]]:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT seed_article_id FROM curious_stories WHERE id = %s", (story_id,))
        story = cur.fetchone()
    if story is None:
        raise RuntimeError(f"Story {story_id} not found")

    seed_id = int(story["seed_article_id"])
    ids = [seed_id]

    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT article_id FROM curious_story_articles "
                "WHERE story_id = %s ORDER BY article_id",
                (story_id,),
            )
            for (article_id,) in cur.fetchall():
                if int(article_id) not in ids:
                    ids.append(int(article_id))
    except psycopg2.Error:
        conn.rollback()
        log.warning("Could not read curious_story_articles; using the seed article only")

    ids = ids[:6]

    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT * FROM articles WHERE id = ANY(%s)", (ids,))
        rows = {int(row["id"]): dict(row) for row in cur.fetchall()}
    conn.rollback()

    articles = []
    for article_id in ids:
        row = rows.get(article_id)
        if row is None:
            continue
        if not is_latin_text(first_value(row, "title", "article_title")):
            log.info("Skipping non-Latin article %s", article_id)
            continue
        url = first_value(row, "url", "link", "article_url")
        if not url:
            continue
        articles.append({
            "id": article_id,
            "title": first_value(row, "title", "article_title"),
            "url": url,
            "source": first_value(row, "source", "source_name"),
            "published": first_value(row, "published", "published_at"),
            "description": first_value(row, "rss_description", "description", "summary"),
        })

    if not articles or articles[0]["id"] != seed_id:
        raise RuntimeError("The seed article is missing or has no URL")
    return articles


def check_scenes(script: dict[str, Any]) -> list[dict[str, Any]]:
    scenes = sorted(script.get("scenes") or [], key=lambda s: s.get("scene_number", 0))
    if not scenes:
        raise RuntimeError("Script has no scenes")
    for index, scene in enumerate(scenes, start=1):
        if scene.get("scene_number") != index:
            raise RuntimeError("Scene numbers must be consecutive from 1")
        if not str(scene.get("narration") or "").strip():
            raise RuntimeError(f"Scene {index} has no narration")
        duration = scene.get("target_duration_seconds")
        if not isinstance(duration, (int, float)) or duration <= 0:
            raise RuntimeError(f"Scene {index} has an invalid target duration")
    return scenes


def build_description(title: str, article: dict[str, Any]) -> str:
    source = article["source"] or "the source article"
    published = str(article.get("published") or "")[:10]
    published_note = f" (published {published})" if published else ""
    return (
        f"{title}\n\n"
        f"Source: {source}{published_note} - {article['url']}\n\n"
        "Automated summary. Statements about people are claims or allegations "
        "as reported by the source and have not been independently verified. "
        "Narration is AI-generated."
    )


def write_scene_manifest(path: Path, run_id: int, script: dict[str, Any],
                         scenes: list[dict[str, Any]], title: str) -> None:
    manifest = {
        "run_id": run_id,
        "language": script.get("language") or "en",
        "estimated_duration_seconds": script.get("estimated_duration_seconds")
        or round(sum(s["target_duration_seconds"] for s in scenes)),
        "scenes": [
            {
                "narration": scene["narration"],
                "visual_type": scene.get("visual_type") or "editorial_b_roll",
                "scene_number": scene["scene_number"],
                "visual_prompt": NEUTRAL_VISUAL_PROMPT,
                "topic_references": [title],
                "target_duration_seconds": scene["target_duration_seconds"],
            }
            for scene in scenes
        ],
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_candidates(path: Path, run_id: int, scenes: list[dict[str, Any]],
                     articles: list[dict[str, Any]], title: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        for index, scene in enumerate(scenes):
            number = int(scene["scene_number"])
            shift = index % len(articles)
            rotated = articles[shift:] + articles[:shift]
            for rank, article in enumerate(rotated[:MAX_CANDIDATES_PER_SCENE], start=1):
                writer.writerow({
                    "scene_number": number,
                    "topic_reference": title,
                    "cluster_id": run_id * 100 + number,
                    "run_id": run_id,
                    "cluster_size": len(articles),
                    "representative_article_id": rotated[0]["id"],
                    "representative_title": rotated[0]["title"],
                    "candidate_rank": rank,
                    "is_representative": str(rank == 1),
                    "article_id": article["id"],
                    "article_title": article["title"],
                    "article_url": article["url"],
                    "source": article["source"],
                    "published": article["published"],
                    "rss_description": article["description"],
                })


def start_record(conn, run_id: int, meta: dict[str, Any]) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE curious_video_jobs SET topic_json = %s, updated_at = NOW() "
            "WHERE id = %s RETURNING id",
            (psycopg2.extras.Json(meta), run_id - RUN_ID_OFFSET),
        )
        pipeline_run_id = int(cur.fetchone()[0])
    conn.commit()
    return pipeline_run_id


def check_render_report(render_dir: Path, issue_date: str, profile, scene_count: int,
                        audio_duration: float) -> Path:
    report_path = render_dir / "render_report_v2.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    if not isinstance(report, dict):
        raise RuntimeError("Render report root must be an object")
    if not render_report_has_issue_date(render_dir=render_dir, issue_date_gmt=issue_date):
        raise RuntimeError("Render report issue date is missing or mismatched")
    if report.get("profile") != profile.name:
        raise RuntimeError(f"Render report profile mismatch: {report.get('profile')!r}")
    expected_canvas = {"width": profile.width, "height": profile.height, "fps": profile.fps}
    if report.get("canvas") != expected_canvas:
        raise RuntimeError(f"Render report canvas mismatch: {report.get('canvas')!r}")
    if len(report["scene_files"]) != scene_count:
        raise RuntimeError("Render report scene count differs from the script")
    if abs(float(report["news_duration_seconds"]) - audio_duration) > 0.1:
        raise RuntimeError("Render report duration differs from the audio manifest")
    return report_path


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    args = parse_args()
    if args.job_id < 1:
        raise ValueError("--job-id must be positive")

    run_id = RUN_ID_OFFSET + args.job_id
    profile = get_video_profile(PROFILE_NAME)

    run_root = ARTIFACTS_ROOT / f"run_{run_id}"
    artifact_root = run_root / "vertical"
    script_dir = run_root / "script"
    audio_dir = run_root / "audio"
    source_assets_dir = run_root / "source_assets"
    render_assets_dir = artifact_root / "render_assets"
    render_dir = artifact_root / "render"

    scene_manifest_path = script_dir / f"scene_manifest_{run_id}.json"
    audio_manifest_path = audio_dir / "audio_manifest.json"
    candidates_path = source_assets_dir / "candidates.csv"
    assets_manifest_path = source_assets_dir / "manifest.csv"
    render_manifest_path = render_assets_dir / "render_manifest.json"
    final_video_path = render_dir / f"final_{run_id}.mp4"

    started = time.monotonic()
    conn = get_conn()
    lock_acquired = False
    claimed = False
    pipeline_run_id: int | None = None

    try:
        if not try_acquire_lock(conn):
            log.error("Another video worker holds the video lock; job %s left untouched", args.job_id)
            return 2
        lock_acquired = True

        job = claim_job(conn, args.job_id)
        claimed = True

        script = job["script_json"]
        scenes = check_scenes(script)
        title = str(script.get("title") or "").strip()[:100]
        if not title:
            raise RuntimeError("Script has no title")

        articles = load_story_articles(conn, int(job["story_id"]))
        description = build_description(title, articles[0])
        issue_date = datetime.now(timezone.utc).date().isoformat()

        if run_root.exists():
            if run_root.parent != ARTIFACTS_ROOT or not run_root.name.startswith("run_9"):
                raise RuntimeError(f"Refusing to delete {run_root}")
            shutil.rmtree(run_root)
        for directory in (script_dir, audio_dir, source_assets_dir, render_assets_dir, render_dir):
            directory.mkdir(parents=True, exist_ok=True)

        pipeline_run_id = start_record(conn, run_id, {
            "stage": "starting",
            "run_id": run_id,
            "profile": profile.name,
            "content_kind": "curious",
            "curious_job_id": args.job_id,
            "story_id": int(job["story_id"]),
            "artifact_root": str(artifact_root),
            "upload_mode": "none",
            "video_title": title,
            "video_description": description,
        })
        set_job_run(conn, args.job_id, pipeline_run_id, run_root)

        (script_dir / "script.json").write_text(
            json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_scene_manifest(scene_manifest_path, run_id, script, scenes, title)
        scene_count = load_scene_count(scene_manifest_path)

        update_pipeline_meta(conn, pipeline_run_id=pipeline_run_id, patch={"stage": "tts"})
        for number in range(1, scene_count + 1):
            run_command([
                sys.executable, "-m", "scripts.cartesia_tts_pilot",
                "--manifest", str(scene_manifest_path),
                "--scene-number", str(number),
                "--output-dir", str(audio_dir),
            ])
        run_command([
            sys.executable, "-m", "scripts.build_audio_manifest",
            "--run-id", str(run_id), "--audio-dir", str(audio_dir),
        ])
        audio_duration = load_audio_duration(audio_manifest_path)

        update_pipeline_meta(conn, pipeline_run_id=pipeline_run_id,
                             patch={"stage": "asset_collection", "audio_duration_seconds": audio_duration})
        write_candidates(candidates_path, run_id, scenes, articles, title)
        asset_env = os.environ.copy()
        asset_env["ASSETS_INPUT_CSV"] = str(candidates_path)
        asset_env["ASSETS_OUTPUT_DIR"] = str(source_assets_dir)
        run_command([sys.executable, "-m", "clustering.collect_cluster_assets"], env=asset_env)

        image_files = [str(name).strip() for name in (script.get("image_files") or []) if str(name).strip()]
        if image_files:
            credits = apply_curated_images(
                assets_manifest_path=assets_manifest_path,
                audio_manifest_path=audio_manifest_path,
                commons_dir=source_assets_dir / "commons",
                titles=image_files,
                use_article_images=bool(script.get("article_images", True)),
            )
            if credits:
                description = (description + "\n\n" + credits)[:5000]
                update_pipeline_meta(conn, pipeline_run_id=pipeline_run_id,
                                     patch={"video_description": description})

        update_pipeline_meta(conn, pipeline_run_id=pipeline_run_id, patch={"stage": "render_manifest"})
        run_command([
            sys.executable, "-m", "scripts.build_render_manifest",
            "--run-id", str(run_id),
            "--issue-date-gmt", issue_date,
            "--profile", profile.name,
            "--audio-manifest", str(audio_manifest_path),
            "--assets-manifest", str(assets_manifest_path),
            "--output-dir", str(render_assets_dir),
            "--max-assets-per-scene", str(DEFAULT_MAX_ASSETS_PER_SCENE),
        ])
        if not render_manifest_path.is_file():
            raise RuntimeError(f"Render manifest was not created: {render_manifest_path}")

        if args.skip_render:
            complete_pipeline_record(
                conn, pipeline_run_id=pipeline_run_id, run_id=run_id, status="success", error=None,
                patch={"stage": "render_manifest_ready", "render_skipped": True,
                       "render_manifest_path": str(render_manifest_path)})
            finish_job(conn, args.job_id, status="script_ready", error=None, finished=False)
            log.info("Stopped after the render manifest: job=%s run_id=%s", args.job_id, run_id)
            return 0

        update_pipeline_meta(conn, pipeline_run_id=pipeline_run_id, patch={"stage": "render"})
        run_command([
            sys.executable, "-m", "scripts.render_news_video_v2",
            "--manifest", str(render_manifest_path),
            "--output-dir", str(render_dir),
        ])

        update_pipeline_meta(conn, pipeline_run_id=pipeline_run_id, patch={"stage": "quality_gate"})
        branding_duration = load_branding_duration(render_dir=render_dir, run_id=run_id)
        if branding_duration is None:
            raise RuntimeError("Final video has no valid matching branding report")

        report_path = check_render_report(render_dir, issue_date, profile, scene_count, audio_duration)
        expected_duration = audio_duration + branding_duration
        video_report = validate_final_video(
            final_path=final_video_path,
            expected_duration_seconds=expected_duration,
            expected_width=profile.width,
            expected_height=profile.height,
            expected_fps=profile.fps,
        )

        complete_pipeline_record(
            conn, pipeline_run_id=pipeline_run_id, run_id=run_id, status="success", error=None,
            patch={
                "stage": "rendered",
                "profile": profile.name,
                "content_kind": "curious",
                "branding_duration_seconds": branding_duration,
                "expected_final_duration_seconds": expected_duration,
                "render_report_path": str(report_path),
                "scene_manifest_path": str(scene_manifest_path),
                "audio_manifest_path": str(audio_manifest_path),
                "source_assets_manifest_path": str(assets_manifest_path),
                "render_manifest_path": str(render_manifest_path),
                "final_video_path": str(final_video_path),
                "final_duration_seconds": video_report["duration_seconds"],
                "duration_delta_seconds": video_report["duration_delta_seconds"],
                "final_video_size_bytes": video_report["size_bytes"],
                "final_video_sha256": video_report["sha256"],
                "upload_mode": "none",
                "youtube_video_id": None,
                "youtube_url": None,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "issue_date_gmt": issue_date,
                "issue_date_text": format_issue_date(issue_date),
            })
        finish_job(conn, args.job_id, status="rendered", error=None, finished=True)

        print(json.dumps({
            "job_id": args.job_id,
            "run_id": run_id,
            "pipeline_run_id": pipeline_run_id,
            "final_video_path": str(final_video_path),
            "final_duration_seconds": video_report["duration_seconds"],
            "title": title,
        }, ensure_ascii=False, indent=2))
        return 0

    except Exception as exc:
        log.exception("Curious video failed: job_id=%s", args.job_id)
        error = f"{type(exc).__name__}: {exc}"

        try:
            conn.rollback()
        except Exception:
            pass

        if pipeline_run_id is not None:
            try:
                complete_pipeline_record(
                    conn, pipeline_run_id=pipeline_run_id, run_id=run_id, status="failed",
                    error=error,
                    patch={"stage": "failed", "error_type": type(exc).__name__,
                           "elapsed_seconds": round(time.monotonic() - started, 3)})
            except Exception:
                log.exception("Could not write the failed pipeline status")

        if claimed:
            try:
                finish_job(conn, args.job_id, status="failed", error=error[:2000], finished=True)
            except Exception:
                log.exception("Could not mark the job as failed")
        return 1

    finally:
        if lock_acquired:
            try:
                conn.rollback()
                release_lock(conn)
            except Exception:
                log.exception("Could not release the video lock")
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
