from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("curious_worker")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "artifacts" / "curious_jobs"
POLL_SECONDS = int(os.getenv("CURIOUS_WORKER_POLL_SECONDS", "30"))
UPLOAD_ENABLED = os.getenv("CURIOUS_UPLOAD_ENABLED", "false").strip().lower() == "true"
MAX_JOBS_PER_DAY = int(os.getenv("CURIOUS_MAX_JOBS_PER_DAY", "10"))
SCRIPT_STALE_MINUTES = 30
PRODUCE_STALE_MINUTES = 90
PRODUCE_TIMEOUT_SECONDS = 3300
UPLOAD_TIMEOUT_SECONDS = 1800


def apply_options(script: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    merged = dict(script)
    title = str(options.get("title") or "").strip()
    if title:
        merged["title"] = title[:100]
    files = [str(name).strip() for name in (options.get("image_files") or []) if str(name).strip()]
    if files:
        merged["image_files"] = files
    if options.get("article_images") is False:
        merged["article_images"] = False
    return merged


def fail_job(conn, job_id: int, message: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE curious_video_jobs SET status = 'failed', error = %s, finished_at = NOW(), "
            "updated_at = NOW() WHERE id = %s",
            (message[:2000], job_id),
        )
    conn.commit()
    log.error("Job %s failed: %s", job_id, message[:300])


def recover_stale(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE curious_video_jobs SET status = 'queued', error = NULL, updated_at = NOW() "
            "WHERE status = 'topic_ready' AND script_json IS NULL "
            "AND updated_at < NOW() - make_interval(mins => %s)",
            (SCRIPT_STALE_MINUTES,),
        )
        requeued = cur.rowcount
        cur.execute(
            "UPDATE curious_video_jobs SET status = 'failed', error = 'Interrupted while producing', "
            "finished_at = NOW(), updated_at = NOW() "
            "WHERE status = 'producing' AND updated_at < NOW() - make_interval(mins => %s)",
            (PRODUCE_STALE_MINUTES,),
        )
        interrupted = cur.rowcount
    conn.commit()
    if requeued or interrupted:
        log.warning("Recovered stale jobs: requeued=%s interrupted=%s", requeued, interrupted)


def oldest_job(conn, status: str, extra: str = "") -> int | None:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT id FROM curious_video_jobs WHERE status = %s {extra} ORDER BY created_at, id LIMIT 1",
            (status,),
        )
        row = cur.fetchone()
    conn.rollback()
    return int(row[0]) if row else None


def claim_script_job(conn) -> dict[str, Any] | None:
    import psycopg2.extras

    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT COUNT(*) AS n FROM curious_video_jobs WHERE started_at > NOW() - INTERVAL '24 hours'")
        if cur.fetchone()["n"] >= MAX_JOBS_PER_DAY:
            conn.rollback()
            return None
        cur.execute(
            """
            UPDATE curious_video_jobs
            SET status = 'topic_ready', attempts = attempts + 1, error = NULL,
                started_at = NOW(), updated_at = NOW()
            WHERE id = (
                SELECT id FROM curious_video_jobs
                WHERE status = 'queued' AND script_json IS NULL
                ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
            )
            RETURNING id, input_type, story_id, topic_json
            """
        )
        row = cur.fetchone()
    conn.commit()
    return dict(row) if row else None


def run_script_step(conn, job: dict[str, Any]) -> None:
    import psycopg2.extras
    from scripts.curious_script import SourceError, generate, load_story_source

    job_id = int(job["id"])
    if job["input_type"] != "story" or not job["story_id"]:
        fail_job(conn, job_id, "Only story jobs are supported by the worker")
        return

    try:
        source = load_story_source(int(job["story_id"]))
        result = generate(source, verify=True)
    except (SourceError, ValueError, OSError) as exc:
        fail_job(conn, job_id, f"source error: {exc}")
        return
    except Exception as exc:
        log.exception("Script generation crashed: job=%s", job_id)
        fail_job(conn, job_id, f"script generation crashed: {type(exc).__name__}: {exc}")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"job_{job_id}_script_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    if result.get("status") != "ok" or not isinstance(result.get("script"), dict):
        detail = (
            result.get("error")
            or "; ".join(str(item) for item in (result.get("errors") or []))
            or result.get("status")
        )
        fail_job(conn, job_id, f"script generation {result.get('status')}: {detail}")
        return

    options = (job.get("topic_json") or {}).get("options") or {}
    script = apply_options(result["script"], options)

    with conn.cursor() as cur:
        cur.execute(
            "UPDATE curious_video_jobs SET script_json = %s, status = 'script_ready', updated_at = NOW() "
            "WHERE id = %s AND status = 'topic_ready'",
            (psycopg2.extras.Json(script), job_id),
        )
    conn.commit()
    log.info("Script ready: job=%s title=%r", job_id, script.get("title"))


def run_module(module: str, job_id: int, timeout: int) -> int:
    command = [sys.executable, "-m", module, "--job-id", str(job_id)]
    log.info("$ %s", " ".join(command))
    try:
        return subprocess.run(command, cwd=PROJECT_ROOT, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        log.error("Timed out after %ss: %s", timeout, " ".join(command))
        return 124


def work_once(conn) -> bool:
    recover_stale(conn)

    job_id = oldest_job(conn, "script_ready")
    if job_id is not None:
        code = run_module("scripts.produce_curious_video", job_id, PRODUCE_TIMEOUT_SECONDS)
        if code == 2:
            log.info("Video lock is busy; job %s will be retried", job_id)
            return False
        if code != 0:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE curious_video_jobs SET status = 'failed', "
                    "error = COALESCE(error, %s), finished_at = NOW(), updated_at = NOW() "
                    "WHERE id = %s AND status IN ('producing', 'script_ready')",
                    (f"producer exited with code {code}", job_id),
                )
            conn.commit()
        return True

    if UPLOAD_ENABLED:
        job_id = oldest_job(conn, "rendered", "AND error IS NULL AND youtube_video_id IS NULL")
        if job_id is not None:
            code = run_module("scripts.upload_curious_video", job_id, UPLOAD_TIMEOUT_SECONDS)
            if code != 0:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE curious_video_jobs SET error = %s, updated_at = NOW() "
                        "WHERE id = %s AND status = 'rendered' AND error IS NULL",
                        (f"upload failed before start (exit {code}); see worker log", job_id),
                    )
                conn.commit()
            return True

    job = claim_script_job(conn)
    if job is not None:
        run_script_step(conn, job)
        return True
    return False


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    from clustering.offline import get_conn

    log.info("Curious worker started: poll=%ss upload_enabled=%s max_jobs_per_day=%s",
             POLL_SECONDS, UPLOAD_ENABLED, MAX_JOBS_PER_DAY)
    conn = None
    while True:
        busy = False
        try:
            if conn is None:
                conn = get_conn()
            busy = work_once(conn)
        except Exception:
            log.exception("Worker iteration failed")
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass
            conn = None
        if not busy:
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
