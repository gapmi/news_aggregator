from __future__ import annotations

import argparse
import json
from pathlib import Path

import psycopg2
import psycopg2.errors
import psycopg2.extras

from clustering.offline import get_conn


def validate_script_shape(script: dict) -> None:
    scenes = script.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise SystemExit("script.scenes must be a non-empty list")
    for index, scene in enumerate(scenes, start=1):
        if scene.get("scene_number") != index:
            raise SystemExit(f"scene numbers must be 1..N, got {scene.get('scene_number')!r} at {index}")
        if not str(scene.get("narration") or "").strip():
            raise SystemExit(f"scene {index} has no narration")
        duration = scene.get("target_duration_seconds")
        if not isinstance(duration, (int, float)) or duration <= 0:
            raise SystemExit(f"scene {index} has invalid target_duration_seconds")
    if not str(script.get("title") or "").strip():
        raise SystemExit("script.title is empty")


def cmd_create(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.script_file).read_text(encoding="utf-8"))
    script = payload.get("script") if isinstance(payload, dict) else None
    if payload.get("status") != "ok" or not isinstance(script, dict):
        raise SystemExit("script file must have status 'ok' and a script object")

    if args.title:
        script["title"] = args.title.strip()
    script["title"] = str(script["title"]).strip()[:100]
    if args.image_file:
        script["image_files"] = [name.strip() for name in args.image_file if name.strip()]
    if args.no_article_images:
        script["article_images"] = False
    validate_script_shape(script)

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            try:
                cur.execute(
                    """
                    INSERT INTO curious_video_jobs
                        (origin, input_type, story_id, requested_by, script_json, status)
                    VALUES ('manual', 'story', %s, 'cli', %s, 'script_ready')
                    RETURNING id
                    """,
                    (args.story_id, psycopg2.extras.Json(script)),
                )
            except psycopg2.errors.UniqueViolation:
                conn.rollback()
                raise SystemExit(f"story {args.story_id} already has an active job")
            job_id = int(cur.fetchone()[0])
        conn.commit()
    finally:
        conn.close()

    print(json.dumps({"job_id": job_id, "run_id": 9_000_000 + job_id,
                      "title": script["title"], "scenes": len(script["scenes"])}))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, story_id, status, attempts, pipeline_run_id,
                       youtube_video_id, LEFT(COALESCE(error, ''), 120) AS error
                FROM curious_video_jobs ORDER BY id DESC LIMIT 20
                """
            )
            for row in cur.fetchall():
                print(dict(row))
    finally:
        conn.close()
    return 0


def cmd_enqueue(args: argparse.Namespace) -> int:
    options = {}
    if args.title:
        options["title"] = args.title.strip()[:100]
    files = [name.strip() for name in args.image_file if name.strip()]
    if files:
        options["image_files"] = files
    if args.no_article_images:
        options["article_images"] = False

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            try:
                cur.execute(
                    "INSERT INTO curious_video_jobs (origin, input_type, story_id, requested_by, topic_json, status) "
                    "VALUES ('manual', 'story', %s, 'cli', %s, 'queued') RETURNING id",
                    (args.story_id, psycopg2.extras.Json({"options": options})),
                )
            except psycopg2.errors.UniqueViolation:
                conn.rollback()
                raise SystemExit(f"story {args.story_id} already has an active job")
            except psycopg2.errors.ForeignKeyViolation:
                conn.rollback()
                raise SystemExit(f"story {args.story_id} does not exist")
            job_id = int(cur.fetchone()[0])
        conn.commit()
    finally:
        conn.close()
    print(json.dumps({"job_id": job_id, "run_id": 9_000_000 + job_id, "status": "queued"}))
    return 0


def cmd_retry(args: argparse.Namespace) -> int:
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE curious_video_jobs SET status = CASE WHEN script_json IS NULL THEN 'queued' "
                "ELSE 'script_ready' END, error = NULL, finished_at = NULL, updated_at = NOW() "
                "WHERE id = %s AND status = 'failed' RETURNING status",
                (args.job_id,),
            )
            row = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    if row is None:
        raise SystemExit(f"job {args.job_id} is not in status 'failed'")
    print(json.dumps({"job_id": args.job_id, "status": row[0]}))
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE curious_video_jobs SET status = 'cancelled', finished_at = NOW(), updated_at = NOW() "
                "WHERE id = %s AND status IN ('queued', 'script_ready', 'failed', 'rendered') RETURNING id",
                (args.job_id,),
            )
            row = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    if row is None:
        raise SystemExit(f"job {args.job_id} cannot be cancelled in its current status")
    print(json.dumps({"job_id": args.job_id, "status": "cancelled"}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage curious video jobs.")
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create")
    create.add_argument("--story-id", type=int, required=True)
    create.add_argument("--script-file", required=True)
    create.add_argument("--title", default=None)
    create.add_argument("--image-file", action="append", default=[],
                        help="Wikimedia Commons file title; repeat for several files")
    create.add_argument("--no-article-images", action="store_true")
    create.set_defaults(func=cmd_create)

    enqueue = sub.add_parser("enqueue")
    enqueue.add_argument("--story-id", type=int, required=True)
    enqueue.add_argument("--title", default=None)
    enqueue.add_argument("--image-file", action="append", default=[])
    enqueue.add_argument("--no-article-images", action="store_true")
    enqueue.set_defaults(func=cmd_enqueue)

    retry = sub.add_parser("retry")
    retry.add_argument("--job-id", type=int, required=True)
    retry.set_defaults(func=cmd_retry)

    cancel = sub.add_parser("cancel")
    cancel.add_argument("--job-id", type=int, required=True)
    cancel.set_defaults(func=cmd_cancel)

    listing = sub.add_parser("list")
    listing.set_defaults(func=cmd_list)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
