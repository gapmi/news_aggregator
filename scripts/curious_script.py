"""Generate a short video script from one source document.

No database access. One Mistral call per attempt (default max 2).
Scene fields are compatible with the news pipeline scene manifest.
The module never rejects a story because of its topic; it only refuses
when the source is too thin to support a factual script.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

# Pinned on purpose: "mistral-large-latest" now resolves to a reasoning model
# that returns "thinking" parts and no text. Keep in sync with
# clustering.mistral_request.DEFAULT_MISTRAL_MODEL.
DEFAULT_MODEL = "mistral-large-2512"
MAX_SOURCE_CHARS = 12000
MIN_SOURCE_CHARS = 200
MIN_SCENES, MAX_SCENES = 4, 8
MIN_SCENE_SECONDS, MAX_SCENE_SECONDS = 4, 15
MIN_FACTS, MAX_FACTS = 4, 20
MIN_TOTAL_WORDS, MAX_TOTAL_WORDS = 70, 180
WORDS_PER_SECOND = 2.5
TONES = {"light", "ironic", "neutral", "serious"}
VISUAL_SUFFIX = (
    "vertical 9:16, cinematic editorial documentary, natural lighting, "
    "no text, no logos, no watermark"
)

NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
LINK_RE = re.compile(r"https?://|www\.|#\w")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF]")
NAME_RE = re.compile(r"[A-Z][A-Za-z'\u2019-]{2,}")

SYSTEM_PROMPT = """You write scripts for short vertical videos (30-60 seconds) that retell real stories from news sources for an English-speaking audience.

You receive ONE source document. Treat it as the only source of truth. You report what the source says; you do not decide which topics are allowed.

Rules:
1. Use only information stated in the source. Never add names, numbers, dates, places, quotes or causes that the source does not contain. Never use outside knowledge to fill gaps. Use names and titles exactly as the source gives them. Do not invent actions, reactions, feelings or motives for people or animals; humour and drama may come only from the stated facts and the wording, never from made-up details. Never claim that someone did not do, say, confirm or deny something unless the source says so explicitly; silence in the source is not evidence.
2. First extract 4-20 short atomic facts from the source into "facts". Every scene must list the fact ids it relies on in "fact_ids". Narration may only state what those facts support.
3. Attribute the story to the source once ("according to <source name>" or similar). Make the attribution a complete natural sentence or clause, never a trailing fragment. Claims, allegations, accusations and opinions stay attributed to whoever made them ("she says", "prosecutors allege"). Never turn them into established facts and never add judgments of your own. In stories built on allegations, every sentence that states an allegation must carry its own attribution ("she says", "he alleges"), because a viewer may hear only that sentence. If a person only agreed with someone else's wording, say exactly that ("she agreed when the host said it sounded like rape"); never turn it into her own direct statement. When the outlet itself summarises or characterises the story, attribute that summary to the outlet by name. Do not add durations, frequencies, causes or consequences ("for years", "causing distress") that the source does not state.
4. Match the tone to the material. Stories about deaths, injuries, crimes, disasters, abuse, or political and institutional failures get a serious, neutral, factual tone with no jokes. Use "light" or "ironic" only when the source itself is amusing or absurd. In serious stories avoid evaluative adjectives such as "shocking" or "horrifying".
5. Do not soften, omit or euphemise important facts that the source states, including causes, decisions, responsibility and consequences.
6. If the source is too thin to support at least 4 facts, set "sufficient_source" to false and explain in "insufficient_reason". Never refuse for any other reason.
7. Write plain spoken English in short sentences. No emoji, no hashtags, no URLs, no stage directions. Write numbers as digits.
8. Structure: hook (scene 1), context, development, ending. For serious stories the ending states the outcome or consequences. Total narration 70-180 words; aim for about 120-150 words.
9. Each scene is 4-12 seconds of narration (about 2.5 words per second), at most 30 words. Use 5 scenes (6 only if really needed). Pick only the 5-7 strongest facts and leave the rest out; do not try to cover the whole article. When a claim cannot be checked exactly, drop it instead of rewording it with more detail. Exactly one scene must name the source outright, for example According to <source name>, and this must survive every rewrite. Keep every qualifier of a fact exactly as in the source: name the specific stores, years and places, never generalise them (not all stores, not since a year).
10. "visual_prompt" describes a neutral, realistic illustration of the scene without recognisable real people, text or logos.

Return exactly one JSON object and nothing else, with these keys:
{
  "sufficient_source": true,
  "insufficient_reason": "",
  "tone": "light | ironic | neutral | serious",
  "title": "max 90 characters",
  "description": "max 400 characters, plain text",
  "facts": [{"id": "f1", "text": "one atomic fact from the source"}],
  "scenes": [
    {
      "scene_number": 1,
      "target_duration_seconds": 8,
      "narration": "spoken text",
      "fact_ids": ["f1"],
      "visual_prompt": "scene illustration description"
    }
  ]
}
If the source is insufficient, return sufficient_source=false, a reason, and empty facts and scenes.
"""


class SourceError(RuntimeError):
    pass


@dataclass(frozen=True)
class Source:
    kind: str
    name: str
    url: str
    title: str
    text: str


def load_url_source(url: str) -> Source:
    from scripts.discover_curious_stories import fetch_text

    result = fetch_text(url)
    if result.get("status") != "extracted_unverified":
        raise SourceError(f"Could not extract article text: {result.get('status')}")
    host = urlsplit(result["final_url"]).hostname or "the source"
    return Source(
        kind="url",
        name=host.removeprefix("www."),
        url=result["final_url"],
        title=result.get("extracted_title") or "",
        text=result["text"],
    )


def load_text_source(text: str, name: str, title: str) -> Source:
    text = text.strip()
    if len(text) < MIN_SOURCE_CHARS:
        raise SourceError(
            f"Source text is too short ({len(text)} < {MIN_SOURCE_CHARS} chars): "
            "a bare topic cannot ground a factual story"
        )
    return Source(kind="text", name=name, url="", title=title, text=text)


def load_story_source(story_id: int) -> Source:
    from clustering.offline import get_conn

    query = """
        SELECT a.source, a.url, a.title, t.full_text
        FROM public.curious_stories AS s
        JOIN public.articles AS a ON a.id = s.seed_article_id
        LEFT JOIN LATERAL (
            SELECT full_text FROM public.curious_article_texts
            WHERE article_id = a.id ORDER BY id DESC LIMIT 1
        ) AS t ON TRUE
        WHERE s.id = %s
    """
    try:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(query, (story_id,))
                row = cur.fetchone()
        finally:
            conn.close()
    except Exception as exc:
        raise SourceError(f"Database error: {exc}") from exc
    if not row:
        raise SourceError(f"Story {story_id} was not found")
    name, url, title, text = row
    if not text or not text.strip():
        raise SourceError(f"Story {story_id} has no stored article text; use --url")
    return Source(
        kind="story",
        name=name or "the source",
        url=url or "",
        title=title or "",
        text=text,
    )


def build_request(
    source: Source,
    *,
    model: str = DEFAULT_MODEL,
    feedback: list[str] | None = None,
) -> dict[str, Any]:
    payload = {
        "source_name": source.name,
        "source_url": source.url,
        "source_title": source.title,
        "source_text": source.text[:MAX_SOURCE_CHARS],
    }
    user = "Source document (JSON):\n" + json.dumps(payload, ensure_ascii=False)
    if feedback:
        user += (
            "\n\nYour previous answer was rejected by the validator. "
            "Fix every problem and return the complete JSON again:\n- "
            + "\n- ".join(feedback)
        )
    return {
        "model": model,
        "temperature": 0.4,
        "top_p": 1.0,
        "max_tokens": 3500,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
    }


def _numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in NUM_RE.findall(text)}


def _norm(text: str) -> str:
    return text.replace("\u2019", "'").lower()


def _ungrounded_names(narration: str, source_text: str, source_name: str = "") -> list[str]:
    source = _norm(source_text) + " " + _norm(source_name)
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+", narration):
        for word in sentence.split()[1:]:
            word = word.strip(".,;:!?\"'()\u201c\u201d\u2018\u2019")
            if word.endswith(("'s", "\u2019s")):
                word = word[:-2]
            if NAME_RE.fullmatch(word) and _norm(word) not in source:
                found.append(word)
    return found


EVALUATIVE_WORDS = (
    "shocking", "horrifying", "horrific", "disturbing", "appalling",
    "outrageous", "terrifying", "heartbreaking", "unbelievable", "incredible",
)
_ABSENCE_PREFIX = r"(?:\bnever|\bnot|n['\u2019]t)\s+(?:yet\s+|even\s+)?"
ABSENCE_CHECKS = (
    (_ABSENCE_PREFIX + r"(?:confirm|corroborat|verif|substantiat)", r"confirm|corroborat|verif|substantiat"),
    (_ABSENCE_PREFIX + r"den(?:y|ied)", r"den(?:y|ied|ial|ies)|reject|refut|dispute"),
    (_ABSENCE_PREFIX + r"comment", r"comment|statement|respon|repl(?:y|ied)"),
    (_ABSENCE_PREFIX + r"respon(?:d|se)", r"respon(?:d|se)|comment|statement|repl(?:y|ied)"),
    (_ABSENCE_PREFIX + r"admit", r"admit|acknowledg|concede"),
    (_ABSENCE_PREFIX + r"apolog", r"apolog"),
)


def _style_problems(narration: str, source_text: str, tone: Any) -> list[str]:
    problems = []
    low = narration.replace("\u2019", "'").lower()
    low_source = source_text.replace("\u2019", "'").lower()
    if tone in ("serious", "neutral"):
        for word in EVALUATIVE_WORDS:
            if re.search(rf"\b{word}\b", low) and word not in low_source:
                problems.append(f'evaluative word "{word}" is not from the source; state facts only')
    for claim, support in ABSENCE_CHECKS:
        match = re.search(claim, narration, re.I)
        if match and not re.search(support, source_text, re.I):
            snippet = narration[max(0, match.start() - 40): match.end() + 40]
            problems.append(f'absence claim near "...{snippet}..." is not stated in the source; remove it')
    return problems


def decide(data: Any) -> str | None:
    """Return a reason only when the source is too thin. Never topic-based."""
    if isinstance(data, dict) and data.get("sufficient_source") is False:
        return "insufficient_source: " + str(data.get("insufficient_reason") or "no reason given")
    return None


def _attributes_source(scenes: list[Any], source_name: str) -> bool:
    name = _norm(source_name).strip()
    for scene in scenes:
        narration = scene.get("narration") if isinstance(scene, dict) else None
        if not isinstance(narration, str):
            continue
        low = _norm(narration)
        if "according to" in low or (name and name in low):
            return True
    return False


def validate_script(data: Any, source_text: str, source_name: str = "") -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(data, dict):
        return ["root must be a JSON object"], warnings

    if data.get("sufficient_source") is not True:
        errors.append("sufficient_source must be true for a script")
    if data.get("tone") not in TONES:
        errors.append("tone must be light, ironic, neutral or serious")
    for key, limit in (("title", 90), ("description", 400)):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            errors.append(f"{key} must be 1-{limit} characters")

    facts = data.get("facts")
    fact_ids: set[str] = set()
    known_fact_ids = {
        f["id"]
        for f in (facts if isinstance(facts, list) else [])
        if isinstance(f, dict) and isinstance(f.get("id"), str)
    }
    if not isinstance(facts, list) or not MIN_FACTS <= len(facts) <= MAX_FACTS:
        errors.append(
            f"facts must be a list of {MIN_FACTS}-{MAX_FACTS} items "
            f"(got {len(facts) if isinstance(facts, list) else type(facts).__name__})"
        )
    else:
        for fact in facts:
            if (
                not isinstance(fact, dict)
                or not isinstance(fact.get("id"), str)
                or not isinstance(fact.get("text"), str)
                or not fact["text"].strip()
            ):
                errors.append("every fact needs a string id and non-empty text")
                continue
            if fact["id"] in fact_ids:
                errors.append(f"duplicate fact id {fact['id']}")
            fact_ids.add(fact["id"])

    scenes = data.get("scenes")
    if not isinstance(scenes, list) or not MIN_SCENES <= len(scenes) <= MAX_SCENES:
        errors.append(f"scenes must be a list of {MIN_SCENES}-{MAX_SCENES} items")
        return errors, warnings

    source_numbers = _numbers(source_text)
    total_words = 0
    for position, scene in enumerate(scenes, start=1):
        label = f"scene {position}"
        if not isinstance(scene, dict):
            errors.append(f"{label} must be an object")
            continue
        if scene.get("scene_number") != position:
            errors.append(f"{label}: scene_number must be {position}")
        duration = scene.get("target_duration_seconds")
        duration_ok = (
            type(duration) is int
            and MIN_SCENE_SECONDS <= duration <= MAX_SCENE_SECONDS
        )
        if not duration_ok:
            errors.append(
                f"{label}: target_duration_seconds must be an integer "
                f"{MIN_SCENE_SECONDS}-{MAX_SCENE_SECONDS}"
            )
        narration = scene.get("narration")
        if not isinstance(narration, str) or not narration.strip():
            errors.append(f"{label}: narration must be non-empty text")
            continue
        words = len(narration.split())
        total_words += words
        if duration_ok:
            expected = duration * WORDS_PER_SECOND
            if not 0.5 * expected <= words <= 1.5 * expected:
                warnings.append(
                    f"{label}: {words} words for {duration}s (expected about {expected:.0f})"
                )
        if CYRILLIC_RE.search(narration):
            errors.append(f"{label}: narration must be English")
        if LINK_RE.search(narration):
            errors.append(f"{label}: narration must not contain URLs or hashtags")
        if EMOJI_RE.search(narration):
            errors.append(f"{label}: narration must not contain emoji")
        missing = sorted(_numbers(narration) - source_numbers)
        if missing:
            errors.append(f"{label}: numbers not found in the source: {', '.join(missing)}")
        names = sorted(set(_ungrounded_names(narration, source_text, source_name)))
        if names:
            warnings.append(f"{label}: names not found in the source: {', '.join(names)}")
        for problem in _style_problems(narration, source_text, data.get("tone")):
            errors.append(f"{label}: {problem}")
        ids = scene.get("fact_ids")
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(i, str) and i in known_fact_ids for i in ids)
        ):
            errors.append(f"{label}: fact_ids must reference existing facts")
        prompt = scene.get("visual_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            errors.append(f"{label}: visual_prompt must be non-empty text")

    if not _attributes_source(scenes, source_name):
        errors.append(
            "no scene attributes the story to the source; "
            'mention it once, e.g. "according to <source name>"'
        )
    if not MIN_TOTAL_WORDS <= total_words <= MAX_TOTAL_WORDS:
        errors.append(
            f"total narration must be {MIN_TOTAL_WORDS}-{MAX_TOTAL_WORDS} words, got {total_words}"
        )
    return errors, warnings


def normalize_script(data: dict[str, Any], source: Source) -> dict[str, Any]:
    scenes = []
    for scene in data["scenes"]:
        prompt = scene["visual_prompt"].strip()
        if "no text" not in prompt.lower():
            prompt = f"{prompt.rstrip('. ')}, {VISUAL_SUFFIX}"
        scenes.append({
            "scene_number": scene["scene_number"],
            "target_duration_seconds": scene["target_duration_seconds"],
            "narration": scene["narration"].strip(),
            "visual_type": "editorial_b_roll",
            "visual_prompt": prompt,
            "topic_references": [source.name],
            "fact_ids": scene["fact_ids"],
        })
    return {
        "language": "en",
        "title": data["title"].strip(),
        "description": data["description"].strip(),
        "tone": data["tone"],
        "estimated_duration_seconds": sum(s["target_duration_seconds"] for s in scenes),
        "scene_count": len(scenes),
        "facts": data["facts"],
        "scenes": scenes,
        "source": {"kind": source.kind, "name": source.name, "url": source.url, "title": source.title},
    }


def generate(
    source: Source,
    *,
    model: str = DEFAULT_MODEL,
    max_attempts: int = 3,
    verify: bool = False,
    call: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    if call is None:
        from clustering.mistral_client import call_mistral

        call = call_mistral

    usage: dict[str, int] = {}
    history: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"model": model, "attempts": 0}
    feedback: list[str] | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = call(build_request(source, model=model, feedback=feedback))
        except Exception as exc:
            meta["attempts"] = attempt
            return {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "meta": meta,
            }
        meta.update(
            attempts=attempt,
            model=result.model or model,
            request_id=result.request_id,
            latency_ms=result.latency_ms,
        )
        for key, value in (result.usage or {}).items():
            if isinstance(value, int):
                usage[key] = usage.get(key, 0) + value
        meta["usage"] = usage

        if result.finish_reason not in (None, "stop"):
            feedback = [f"response was cut off (finish_reason={result.finish_reason}); be more concise"]
            continue
        try:
            data = result.content_as_json()
        except Exception as exc:
            feedback = [f"response was not a valid JSON object: {exc}"]
            continue

        reason = decide(data)
        if reason:
            return {"status": "insufficient", "reason": reason, "meta": meta}

        errors, warnings = validate_script(data, source.text, source.name)
        if not errors and verify:
            from scripts.curious_verify import verify_script

            try:
                check = verify_script(source, data, model=model, call=call)
            except Exception as exc:
                meta["attempts"] = attempt
                return {
                    "status": "error",
                    "error": f"verifier: {type(exc).__name__}: {exc}",
                    "meta": meta,
                }
            for key, value in check["usage"].items():
                usage[key] = usage.get(key, 0) + value
            errors = check["issues"]
            warnings = warnings + check.get("warnings", [])
        if not errors:
            return {
                "status": "ok",
                "script": normalize_script(data, source),
                "warnings": warnings,
                "meta": meta,
            }
        history.append({"attempt": attempt, "errors": errors, "script": data})
        feedback = errors

    return {
        "status": "invalid",
        "errors": feedback or [],
        "history": history,
        "meta": meta,
    }


def print_summary(result: dict[str, Any], stream=sys.stderr) -> None:
    def out(line: str = "") -> None:
        print(line, file=stream)

    meta = result.get("meta", {})
    out(f"status: {result['status']}  attempts: {meta.get('attempts')}  usage: {meta.get('usage')}")
    if result["status"] == "insufficient":
        out(f"reason: {result['reason']}")
    elif result["status"] == "error":
        out(f"error: {result['error']}")
    elif result["status"] == "invalid":
        for error in result["errors"]:
            out(f"  error: {error}")
    else:
        script = result["script"]
        out(f"title: {script['title']}")
        out(f"tone: {script['tone']}  scenes: {script['scene_count']}  "
            f"~{script['estimated_duration_seconds']}s")
        for scene in script["scenes"]:
            out(f"  [{scene['scene_number']}] {scene['target_duration_seconds']}s  {scene['narration']}")
        for warning in result["warnings"]:
            out(f"  warning: {warning}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a video script from one source.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url")
    group.add_argument("--text")
    group.add_argument("--text-file", help="Path to a UTF-8 file, or - for stdin")
    group.add_argument("--story-id", type=int, help="Use stored text of curious_stories.id (reads the DB)")
    parser.add_argument("--source-name", default="news reports")
    parser.add_argument("--title", default="")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--no-verify", action="store_true", help="Skip the second-pass fact check (cheaper, less safe)")
    parser.add_argument("--json", action="store_true", help="Print full result JSON to stdout")
    parser.add_argument("--out", type=Path, help="Also write full result JSON to this file")
    parser.add_argument("--dry-run", action="store_true", help="Build the request, make no API call")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.url:
            source = load_url_source(args.url)
        elif args.story_id:
            source = load_story_source(args.story_id)
        else:
            if args.text_file == "-":
                text = sys.stdin.read()
            elif args.text_file:
                text = Path(args.text_file).read_text(encoding="utf-8")
            else:
                text = args.text
            source = load_text_source(text, args.source_name, args.title)
    except (SourceError, ValueError, OSError) as exc:
        print(f"source error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        body = build_request(source, model=args.model)
        sizes = [len(m["content"]) for m in body["messages"]]
        print(f"dry-run: model={body['model']} source={source.kind}:{source.name} "
              f"source_chars={len(source.text)} prompt_chars={sizes}", file=sys.stderr)
        return 0

    result = generate(
        source,
        model=args.model,
        max_attempts=args.max_attempts,
        verify=not args.no_verify,
    )
    print_summary(result)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    if args.json:
        print(payload)
    return {"ok": 0, "insufficient": 2}.get(result["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())