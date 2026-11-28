"""Second-pass fact check: compare a generated script with its source (one LLM call)."""
from __future__ import annotations

import json
from typing import Any, Callable

MAX_SOURCE_CHARS = 12000
ISSUE_TYPES = {"unsupported", "unattributed_claim", "absence_claim", "misattributed", "evaluative"}

VERIFIER_PROMPT = """You are a strict fact-checker for short news-video scripts.

You receive a SOURCE document and a SCRIPT written from it. Check every narration sentence against the source and report only real problems:
- unsupported: states a fact, number, name, motive, reaction or cause that the source does not contain, or intensifies it beyond what the source says.
- unattributed_claim: states an allegation, accusation, claim or opinion as plain fact, or without its own attribution to whoever made it, when the source presents it as someone's claim.
- absence_claim: says that someone did not do, say, confirm, deny or respond to something, unless the source says so explicitly.
- misattributed: credits a statement or characterisation to the wrong person or outlet, or credits the source for something it does not say.
- evaluative: adds the writer's own judgment or an emotionally loaded adjective that is not a quote from the source.
Pay particular attention to added durations, frequencies, amounts, causes and consequences ("for years", "causing distress"), and to verbs that make a statement stronger or weaker than the source (agreed vs said, claimed vs proved). Do not report style preferences. Do not report omissions. A paraphrase that preserves the meaning is fine.
Set "severity" to "major" when a viewer would be misled about who did what, how much, when or why, or when an allegation is presented as fact. Use "minor" only for harmless imprecision of wording that does not change the meaning.

Return one JSON object only:
{"issues": [{"scene_number": 1, "type": "unsupported", "severity": "major", "sentence": "the exact sentence", "explanation": "short reason"}]}
Return {"issues": []} if the script is faithful to the source."""


def build_verify_request(
    source_text: str,
    source_name: str,
    scenes: list[Any],
    model: str,
) -> dict[str, Any]:
    payload = {
        "source_name": source_name,
        "source_text": source_text[:MAX_SOURCE_CHARS],
        "script": [
            {"scene_number": s.get("scene_number"), "narration": s.get("narration")}
            for s in scenes
            if isinstance(s, dict)
        ],
    }
    return {
        "model": model,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 2000,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": VERIFIER_PROMPT},
            {
                "role": "user",
                "content": "Check this script against the source (JSON):\n"
                + json.dumps(payload, ensure_ascii=False),
            },
        ],
    }


def parse_issues(answer: Any) -> tuple[list[str], list[str]]:
    """Return (major, minor). Missing or unknown severity counts as major."""
    if not isinstance(answer, dict) or not isinstance(answer.get("issues"), list):
        return ["verifier returned an invalid response"], []
    major: list[str] = []
    minor: list[str] = []
    for item in answer["issues"]:
        if not isinstance(item, dict):
            major.append("verifier returned a malformed issue")
            continue
        kind = item.get("type") if item.get("type") in ISSUE_TYPES else "unsupported"
        text = (
            f"fact-check scene {item.get('scene_number')}: [{kind}] "
            f"{item.get('sentence', '')} -- {item.get('explanation', '')}"
        )
        (minor if item.get("severity") == "minor" else major).append(text)
    return major, minor


def verify_script(
    source: Any,
    data: Any,
    *,
    model: str,
    call: Callable[[dict[str, Any]], Any],
) -> dict[str, Any]:
    """Fail closed: an unusable verifier answer counts as a major issue."""
    scenes = data.get("scenes") if isinstance(data, dict) else None
    if not isinstance(scenes, list):
        return {"issues": ["script has no scenes to verify"], "warnings": [], "usage": {}}
    result = call(build_verify_request(source.text, source.name, scenes, model))
    usage = {k: v for k, v in (result.usage or {}).items() if isinstance(v, int)}
    if result.finish_reason not in (None, "stop"):
        return {
            "issues": [f"verifier response was cut off (finish_reason={result.finish_reason})"],
            "warnings": [],
            "usage": usage,
        }
    try:
        answer = result.content_as_json()
    except Exception:
        return {"issues": ["verifier returned an invalid response"], "warnings": [], "usage": usage}
    major, minor = parse_issues(answer)
    return {"issues": major, "warnings": minor, "usage": usage}
