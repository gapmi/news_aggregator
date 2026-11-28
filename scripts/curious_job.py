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

    listing = sub.add_parser("list")
    listing.set_defaults(func=cmd_list)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
