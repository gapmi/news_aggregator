from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import psycopg2.extras

from clustering.offline import get_conn
from scripts.run_video_pipeline import ARTIFACTS_ROOT
import scripts.upload_youtube_video as base_upload
from scripts.upload_youtube_video import (
    build_youtube_client,
    load_credentials,
    resumable_upload,
)

log = logging.getLogger("upload_curious_video")

RUN_ID_OFFSET = 9_000_000
LOCK_SQL = "SELECT pg_try_advisory_lock(hashtextextended('curious_video_upload', 0))"
UNLOCK_SQL = "SELECT pg_advisory_unlock(hashtextextended('curious_video_upload', 0))"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload one rendered curious video as private.")
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_job(conn, job_id: int) -> dict:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            "SELECT id, status, topic_json, youtube_video_id FROM curious_video_jobs WHERE id = %s",
            (job_id,),
        )
        row = cur.fetchone()
    conn.rollback()
    if row is None:
        raise RuntimeError(f"Job {job_id} not found")
    return dict(row)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    args = parse_args()
    if args.job_id < 1:
        raise ValueError("--job-id must be positive")

    run_id = RUN_ID_OFFSET + args.job_id
    expected_path = ARTIFACTS_ROOT / f"run_{run_id}" / "vertical" / "render" / f"final_{run_id}.mp4"

    conn = get_conn()
    lock_acquired = False
    claimed = False

    try:
        job = load_job(conn, args.job_id)
        if job["status"] != "rendered" or job["youtube_video_id"]:
            raise RuntimeError(
                f"Job {args.job_id} is not uploadable: status={job['status']!r}, "
                f"youtube_video_id={job['youtube_video_id']!r}"
            )

        meta = job["topic_json"] or {}
        title = str(meta.get("video_title") or "").strip()[:100]
        description = str(meta.get("video_description") or "").strip()[:5000]
        if not title or not description:
            raise RuntimeError("Job has no video_title or video_description")

        recorded = meta.get("final_video_path")
        if not isinstance(recorded, str) or Path(recorded).resolve() != expected_path.resolve():
            raise RuntimeError(f"Recorded video path does not match the expected path: {expected_path}")
        if not expected_path.is_file() or expected_path.stat().st_size < 1_000_000:
            raise RuntimeError(f"Video file is missing or too small: {expected_path}")

        metadata = {"title": title, "description": description}
        summary = {
            "job_id": args.job_id,
            "video_path": str(expected_path),
            "video_size_bytes": expected_path.stat().st_size,
            "privacy_status": "private",
            **metadata,
        }

        if args.dry_run:
            print(json.dumps({"status": "dry_run", **summary}, ensure_ascii=False, indent=2))
            return 0

        token_file = os.environ.get("CURIOUS_YOUTUBE_TOKEN_FILE", "").strip()
        expected_channel = os.environ.get("CURIOUS_YOUTUBE_CHANNEL_ID", "").strip()
        if not token_file or not expected_channel:
            raise RuntimeError(
                "CURIOUS_YOUTUBE_TOKEN_FILE and CURIOUS_YOUTUBE_CHANNEL_ID must be set; "
                "refusing to use the news channel token"
            )
        token_path = Path(token_file)
        if not token_path.is_file():
            raise RuntimeError(f"Curious YouTube token file not found: {token_path}")
        if token_path.resolve() == Path(base_upload.TOKEN_FILE).resolve():
            raise RuntimeError("The curious token file must differ from the news token file")
        base_upload.TOKEN_FILE = token_path

        with conn.cursor() as cur:
            cur.execute(LOCK_SQL)
            lock_acquired = bool(cur.fetchone()[0])
        conn.commit()
        if not lock_acquired:
            raise RuntimeError("Another curious upload is running")

        with conn.cursor() as cur:
            cur.execute(
                "UPDATE curious_video_jobs SET status = 'uploading', youtube_privacy_status = 'private', "
                "error = NULL, updated_at = NOW() "
                "WHERE id = %s AND status = 'rendered' AND youtube_video_id IS NULL",
                (args.job_id,),
            )
            claimed = cur.rowcount == 1
        conn.commit()
        if not claimed:
            raise RuntimeError("Could not claim the job for upload")

        credentials = load_credentials()
        youtube = build_youtube_client(credentials)
        response = resumable_upload(
            youtube=youtube,
            video_path=expected_path,
            metadata=metadata,
            privacy_status="private",
            made_for_kids=False,
        )

        actual_channel = str((response.get("snippet") or {}).get("channelId") or "")
        if actual_channel and actual_channel != expected_channel:
            log.critical("Uploaded to an UNEXPECTED channel: expected=%s actual=%s video=%s",
                         expected_channel, actual_channel, response.get("id"))
            raise RuntimeError(
                f"Uploaded to unexpected channel {actual_channel}; remove video {response.get('id')} manually")
        if not actual_channel:
            log.warning("YouTube response had no channelId; channel not verified")
        video_id = response.get("id")
        if not isinstance(video_id, str) or not video_id.strip():
            raise RuntimeError("YouTube returned no video ID; reconcile manually")
        video_id = video_id.strip()
        url = f"https://www.youtube.com/watch?v={video_id}"

        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE curious_video_jobs SET status = 'published', youtube_video_id = %s, "
                    "youtube_privacy_status = 'private', finished_at = NOW(), updated_at = NOW(), "
                    "topic_json = topic_json || %s::jsonb WHERE id = %s AND status = 'uploading'",
                    (video_id, json.dumps({"youtube_url": url, "upload_state": "uploaded"}), args.job_id),
                )
            conn.commit()
        except Exception:
            log.critical("Uploaded to YouTube but DB write failed: job=%s video_id=%s", args.job_id, video_id)
            raise

        print(json.dumps({"status": "uploaded", "youtube_video_id": video_id,
                          "youtube_url": url, "privacy_status": "private"}, ensure_ascii=False, indent=2))
        return 0

    except Exception as exc:
        log.exception("Curious upload failed: job=%s", args.job_id)
        if claimed:
            try:
                conn.rollback()
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE curious_video_jobs SET error = %s, updated_at = NOW() WHERE id = %s",
                        (f"Upload state uncertain, reconcile manually: {type(exc).__name__}: {exc}"[:2000],
                         args.job_id),
                    )
                conn.commit()
            except Exception:
                log.exception("Could not record the upload error")
        return 1

    finally:
        if lock_acquired:
            try:
                conn.rollback()
                with conn.cursor() as cur:
                    cur.execute(UNLOCK_SQL)
                conn.commit()
            except Exception:
                log.exception("Could not release the upload lock")
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
