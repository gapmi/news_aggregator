import dataclasses
import json
import re
from typing import Any

_SCENE_ERROR = re.compile(r"^\s*(?:-\s*)?Scene (\d+)\b")


def _first_topic(scene: dict[str, Any]) -> str | None:
    refs = scene.get("topic_references") or []
    return refs[0] if refs and isinstance(refs[0], str) else None


def restore_untouched_scenes(
    old_raw: str,
    new_raw: str,
    errors: list[str],
) -> tuple[str, list[str]]:
    flagged_numbers: set[int] = set()
    for error in errors:
        match = _SCENE_ERROR.match(error)
        if not match:
            return new_raw, []
        flagged_numbers.add(int(match.group(1)))

    try:
        old = json.loads(old_raw)
        new = json.loads(new_raw)
    except (TypeError, ValueError):
        return new_raw, []

    old_scenes = old.get("scenes") if isinstance(old, dict) else None
    new_scenes = new.get("scenes") if isinstance(new, dict) else None
    if not isinstance(old_scenes, list) or not isinstance(new_scenes, list):
        return new_raw, []

    flagged_topics: set[str] = set()
    by_topic: dict[str, list[dict[str, Any]]] = {}
    for scene in old_scenes:
        if not isinstance(scene, dict):
            continue
        topic = _first_topic(scene)
        if topic is None:
            continue
        by_topic.setdefault(topic, []).append(scene)
        if scene.get("scene_number") in flagged_numbers:
            flagged_topics.add(topic)

    restored: list[str] = []
    for index, scene in enumerate(new_scenes):
        if not isinstance(scene, dict):
            continue
        topic = _first_topic(scene)
        candidates = by_topic.get(topic or "", [])
        if topic is None or topic in flagged_topics or len(candidates) != 1:
            continue
        original = dict(candidates[0])
        original["scene_number"] = scene.get("scene_number")
        if original != scene:
            new_scenes[index] = original
            restored.append(topic)

    if not restored:
        return new_raw, []

    ordered = sorted(
        (s for s in new_scenes if isinstance(s, dict)),
        key=lambda s: s.get("scene_number") or 0,
    )
    narration = new.setdefault("narration_script", {})
    narration["full_voiceover"] = " ".join(
        str(s.get("narration", "")).strip() for s in ordered
    )
    durations = [s.get("duration_seconds") for s in ordered]
    if all(isinstance(d, int) for d in durations):
        new.setdefault("video_metadata", {})[
            "estimated_duration_seconds"
        ] = sum(durations)

    return json.dumps(new, ensure_ascii=False, indent=2), restored


def restore_untouched_scenes_result(repair_result, old_raw, errors):
    new_content, restored = restore_untouched_scenes(
        old_raw, repair_result.content, errors,
    )
    if not restored:
        return repair_result
    print(f"repair_restored_scenes={restored}")
    try:
        return dataclasses.replace(repair_result, content=new_content)
    except TypeError:
        repair_result.content = new_content
        return repair_result
