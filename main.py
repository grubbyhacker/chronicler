import argparse
import asyncio
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted, TooManyRequests
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound, TranscriptsDisabled
from yt_dlp import YoutubeDL


DEFAULT_BACKLOG_DEPTH = 5
DEFAULT_TRANSCRIPT_LANGUAGES = ["en", "en-US", "en-GB"]
DEFAULT_GEMINI_MODEL = "models/gemini-2.5-flash"
DEFAULT_GEMINI_CONCURRENCY = 2
DEFAULT_GEMINI_TEMPERATURE = 0.1
RETRY_GEMINI_TEMPERATURE = 0.05
CHUNK_TARGET_WORDS = 800
CHUNK_MIN_WORDS = 650
CHUNK_MAX_WORDS = 900
CHUNK_OVERLAP_WORDS = 100
CHUNK_COMPRESSION_THRESHOLD = 0.40
TAIL_CHUNK_MIN_WORDS = 300
MAX_GEMINI_RETRIES = 3
DEFAULT_RETRY_DELAY_SECONDS = 20.0
STATE_FILE_NAME = "state.json"
SOURCES_FILE_NAME = "sources.json"

FILLER_WORD_PATTERN = re.compile(
    r"\b(?:um+|uh+|er+|ah+|you know|i mean|sort of|kind of)\b",
    flags=re.IGNORECASE,
)
CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
WHITESPACE_PATTERN = re.compile(r"[ \t]+")
BLANK_LINE_PATTERN = re.compile(r"\n{3,}")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
WORD_PATTERN = re.compile(r"\b\w+\b")
RETRY_DELAY_PATTERN = re.compile(r"retry in ([0-9.]+)s", flags=re.IGNORECASE)

TOPIC_MARKERS = (
    "the first one is",
    "first up",
    "another thing",
    "the next one",
    "the takeaway is",
    "the point is",
    "here's the thing",
    "now let's",
    "let's get to",
    "for intermediate users",
    "for advanced users",
    "and the first one is",
)

SYSTEM_INSTRUCTIONS = """You are a Technical Verbatim Editor. Your job is to clean up a transcript for readability without losing the speaker's original phrasing, intensity, or technical slang.

The Golden Rule: If the speaker used a specific metaphor, joke, or punchy sentence, keep it exactly as said. Do not summarize it into generic professional prose.

Requirements:
- Selective Pruning: ONLY remove disfluencies, repetitive stammers, and the forbidden categories: ads, sponsorships, and "like and subscribe" filler.
- No Paraphrasing: Do not reword sentences to be better. If the speaker said "the models are likely to drop," do not change it to "the models will be released."
- Preserve Personality: Keep YouTube-isms or industry slang if they add flavor, such as "LLM psychosis," "narrow pipe," or "barnacles on a ship."
- Preserve Specifics: Preserve all numerical metrics, dollar amounts, and specific technical references exactly as stated, including items like Nvidia GB300 and $250,000 token spend.
- Thematic Grouping: Your only creative task is to group the existing sentences into logical H2 headers.
- Source Grounding: Only include information explicitly stated in the transcript. Do not supplement with external knowledge or common-sense additions.
- Value Priority: The user value for this project is derived from literal technical accuracy, not brevity.

Example of Correct vs. Incorrect Refinement:
Raw: "I think these models are just gonna, like, explode in cost because of the GB300 chips. It's gonna be wild."
Incorrect (Too much change): "The speaker expects a significant price increase for future models due to new hardware."
Correct (Verbatim Refined): "I think these models are just going to explode in cost because of the GB300 chips. It's going to be wild."

Structure:
1. A single H1 title using the sanitized video title.
2. A blockquote beginning with "Key Thesis:" that states a 1-2 sentence core claim using the speaker's direct language.
3. H2 thematic sections with refined prose that stays as close to the transcript as possible.
4. A final H2 section titled "Key Takeaways" with bullet points using phrases from the text.

If the output sounds like a generic AI summary, you have failed. If it sounds like the speaker wrote a blog post, you have succeeded.
"""

CHUNK_SYSTEM_INSTRUCTIONS = """You are refining one local chunk of a transcript, not rewriting a whole article.

Rules:
- Refine ONLY the primary chunk.
- Overlap context exists only to preserve continuity at boundaries. Do not repeat it unless it is required to complete a sentence that begins in the primary chunk.
- Preserve direct phrasing, metaphors, slang, examples, numbers, and intensity.
- Preserve all numerical metrics, dollar amounts, and specific technical references exactly as stated.
- Remove only filler, disfluencies, and obvious ad-read or housekeeping material.
- Do not summarize globally.
- Do not invent transitions, examples, or conclusions not present in the chunk.
- The user value for this project is derived from literal technical accuracy, not brevity.

Return strict JSON only.
"""

AGGREGATOR_SYSTEM_INSTRUCTIONS = """You are a lightweight editorial coordinator.

You are not allowed to rewrite article body prose. You may only:
- propose a concise key thesis
- normalize section headings
- suggest short transition sentences
- produce key takeaways from already-covered points

Return strict JSON only.
"""

JSON_REPAIR_SYSTEM_INSTRUCTIONS = """You repair malformed model output into valid JSON.

Rules:
- Return valid JSON only.
- Preserve the original fields and values as closely as possible.
- Do not add commentary or markdown fences.
"""

DEFAULT_GEMINI_API_KEY_SECRET_PATH = "/run/secrets/gemini_api_key"


@dataclass(slots=True)
class TranscriptUnit:
    raw_text: str
    normalized_text: str
    refined_text: str


@dataclass(slots=True)
class Paths:
    output_dir: Path
    debug_dir: Path
    config_dir: Path
    logs_dir: Path
    state_file: Path
    sources_file: Path


@dataclass(slots=True)
class SourcePaths:
    output_dir: Path
    debug_dir: Path


@dataclass(slots=True)
class SourceConfig:
    id: str
    url: str
    enabled: bool
    backlog_depth: int


@dataclass(slots=True)
class TranscriptChunk:
    index: int
    primary_text: str
    overlap_text: str
    raw_primary_text: str
    normalized_primary_text: str
    raw_overlap_text: str
    normalized_overlap_text: str
    start_word: int
    end_word: int
    source_units: list[TranscriptUnit]


@dataclass(slots=True)
class ChunkResult:
    index: int
    suggested_heading: str
    refined_markdown: str
    covered_points: list[str]
    transition_out: str
    input_words: int
    output_words: int
    compression_drop: float
    retried: bool


class HardQuotaExhaustedError(RuntimeError):
    """Raised when Gemini reports a non-recoverable quota exhaustion condition."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-shot YouTube transcript ETL agent.")
    parser.add_argument(
        "--source-url",
        default=os.getenv("YOUTUBE_SOURCE_URL"),
        help="One-off YouTube channel URL to inspect without using sources.json.",
    )
    parser.add_argument(
        "--source",
        help="Run only the configured source with this source ID.",
    )
    parser.add_argument(
        "--all-sources",
        action="store_true",
        help="Process all enabled sources from sources.json.",
    )
    parser.add_argument(
        "--backlog-depth",
        type=int,
        default=int(os.getenv("BACKLOG_DEPTH", DEFAULT_BACKLOG_DEPTH)),
        help="Fallback backlog depth for one-off runs or sources missing an explicit value.",
    )
    parser.add_argument(
        "--gemini-model",
        default=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        help="Gemini model name.",
    )
    parser.add_argument(
        "--gemini-concurrency",
        type=int,
        default=int(os.getenv("GEMINI_CONCURRENCY", DEFAULT_GEMINI_CONCURRENCY)),
        help="Maximum concurrent Gemini requests.",
    )
    parser.add_argument(
        "--gemini-temperature",
        type=float,
        default=float(os.getenv("GEMINI_TEMPERATURE", DEFAULT_GEMINI_TEMPERATURE)),
        help="Gemini sampling temperature. Lower values preserve transcript phrasing more strictly.",
    )
    parser.add_argument(
        "--transcript-languages",
        nargs="+",
        default=os.getenv("TRANSCRIPT_LANGUAGES", ",".join(DEFAULT_TRANSCRIPT_LANGUAGES)).split(","),
        help="Preferred transcript languages, ordered by priority.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.getenv("OUTPUT_DIR", "output"),
        help="Directory for processed Markdown output.",
    )
    parser.add_argument(
        "--debug-dir",
        default=os.getenv("DEBUG_DIR", "debug"),
        help="Directory for raw transcript output.",
    )
    parser.add_argument(
        "--config-dir",
        default=os.getenv("CONFIG_DIR", "config"),
        help="Directory for state persistence.",
    )
    parser.add_argument(
        "--logs-dir",
        default=os.getenv("LOGS_DIR", "logs"),
        help="Directory for log files.",
    )
    parser.add_argument(
        "--sources-file",
        default=os.getenv("SOURCES_FILE", SOURCES_FILE_NAME),
        help="Tracked JSON file describing configured YouTube sources.",
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Run transcript fetch, normalization, chunking, and outputs without calling Gemini.",
    )
    return parser.parse_args()


def load_secret_from_file(secret_path: str) -> str:
    path = Path(secret_path)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def build_paths(args: argparse.Namespace) -> Paths:
    output_dir = Path(args.output_dir).resolve()
    debug_dir = Path(args.debug_dir).resolve()
    config_dir = Path(args.config_dir).resolve()
    logs_dir = Path(args.logs_dir).resolve()

    for directory in (output_dir, debug_dir, config_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return Paths(
        output_dir=output_dir,
        debug_dir=debug_dir,
        config_dir=config_dir,
        logs_dir=logs_dir,
        state_file=config_dir / STATE_FILE_NAME,
        sources_file=Path(args.sources_file).resolve(),
    )


def configure_logging(logs_dir: Path) -> None:
    log_file = logs_dir / "chronicler.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def build_source_paths(paths: Paths, source: SourceConfig) -> SourcePaths:
    output_dir = paths.output_dir / source.id
    debug_dir = paths.debug_dir / source.id
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    return SourcePaths(output_dir=output_dir, debug_dir=debug_dir)


def slugify_source_id(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "adhoc-source"


def load_sources(paths: Paths, args: argparse.Namespace) -> list[SourceConfig]:
    if args.source_url:
        return [
            SourceConfig(
                id=slugify_source_id(args.source or args.source_url),
                url=args.source_url,
                enabled=True,
                backlog_depth=args.backlog_depth,
            )
        ]

    if not paths.sources_file.exists():
        raise FileNotFoundError(f"Missing sources file: {paths.sources_file}")

    payload = json.loads(paths.sources_file.read_text(encoding="utf-8"))
    raw_sources = payload.get("sources", [])
    sources: list[SourceConfig] = []
    seen_ids: set[str] = set()

    for item in raw_sources:
        source_id = str(item.get("id", "")).strip()
        source_url = str(item.get("url", "")).strip()
        if not source_id or not source_url:
            raise ValueError("Each source entry must include non-empty 'id' and 'url' fields.")
        if source_id in seen_ids:
            raise ValueError(f"Duplicate source id in sources file: {source_id}")
        seen_ids.add(source_id)
        sources.append(
            SourceConfig(
                id=source_id,
                url=source_url,
                enabled=bool(item.get("enabled", True)),
                backlog_depth=int(item.get("backlog_depth", args.backlog_depth)),
            )
        )

    if args.source:
        filtered = [source for source in sources if source.id == args.source]
        if not filtered:
            raise ValueError(f"Unknown source id: {args.source}")
        return filtered

    enabled_sources = [source for source in sources if source.enabled]
    if args.all_sources:
        return enabled_sources
    return enabled_sources


def load_state(state_file: Path) -> dict[str, Any]:
    if not state_file.exists():
        return {"sources": {}}

    with state_file.open("r", encoding="utf-8") as handle:
        state = json.load(handle)

    if "sources" not in state or not isinstance(state.get("sources"), dict):
        state = {"sources": {}}
    return state


def save_state(state_file: Path, state: dict[str, Any]) -> None:
    with state_file.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)


def get_source_state(state: dict[str, Any], source: SourceConfig) -> dict[str, Any]:
    sources_state = state.setdefault("sources", {})
    source_state = sources_state.setdefault(
        source.id,
        {
            "processed_video_ids": [],
            "last_run": None,
            "backlog_depth": source.backlog_depth,
            "source_url": source.url,
            "enabled": source.enabled,
        },
    )
    source_state.setdefault("processed_video_ids", [])
    source_state.setdefault("last_run", None)
    source_state["backlog_depth"] = source.backlog_depth
    source_state["source_url"] = source.url
    source_state["enabled"] = source.enabled
    return source_state


def clean_text(text: str) -> str:
    text = CONTROL_CHAR_PATTERN.sub("", text)
    text = FILLER_WORD_PATTERN.sub("", text)
    text = WHITESPACE_PATTERN.sub(" ", text)
    text = re.sub(r" ?([,.;:!?])", r"\1", text)
    text = BLANK_LINE_PATTERN.sub("\n\n", text)
    return text.strip()


def normalize_transcript_for_reading(text: str) -> str:
    normalized = re.sub(r"\s*\n\s*", " ", text)
    normalized = CONTROL_CHAR_PATTERN.sub("", normalized)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    normalized = re.sub(r" ?([,.;:!?])", r"\1", normalized)
    return normalized.strip()


def normalize_languages(languages: list[str]) -> list[str]:
    cleaned = [language.strip() for language in languages if language and language.strip()]
    return cleaned or DEFAULT_TRANSCRIPT_LANGUAGES


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def count_words(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def last_words(text: str, count: int) -> str:
    words = text.split()
    if len(words) <= count:
        return text
    return " ".join(words[-count:])


def first_sentence(text: str) -> str:
    for sentence in SENTENCE_SPLIT_PATTERN.split(text):
        sentence = sentence.strip()
        if sentence:
            return sentence
    return ""


def last_sentence(text: str) -> str:
    sentences = [sentence.strip() for sentence in SENTENCE_SPLIT_PATTERN.split(text) if sentence.strip()]
    return sentences[-1] if sentences else ""


def topic_marker_score(sentence: str) -> int:
    lowered = sentence.strip().lower()
    return sum(1 for marker in TOPIC_MARKERS if lowered.startswith(marker))


def split_transcript_units(transcript: str) -> list[TranscriptUnit]:
    normalized = re.sub(r"\s*\n\s*", " ", transcript)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized).strip()
    sentences = [sentence.strip() for sentence in SENTENCE_SPLIT_PATTERN.split(normalized) if sentence.strip()]
    if not sentences:
        return []

    units: list[TranscriptUnit] = []
    current: list[TranscriptUnit] = []
    current_words = 0

    for sentence in sentences:
        unit = TranscriptUnit(
            raw_text=sentence,
            normalized_text=normalize_transcript_for_reading(sentence),
            refined_text=clean_text(sentence),
        )
        sentence_words = count_words(unit.refined_text)
        marker_hit = topic_marker_score(unit.refined_text) > 0

        if current and (marker_hit or current_words + sentence_words > 180):
            units.append(
                TranscriptUnit(
                    raw_text=" ".join(item.raw_text for item in current).strip(),
                    normalized_text=" ".join(item.normalized_text for item in current).strip(),
                    refined_text=" ".join(item.refined_text for item in current).strip(),
                )
            )
            current = []
            current_words = 0

        current.append(unit)
        current_words += sentence_words

    if current:
        units.append(
            TranscriptUnit(
                raw_text=" ".join(item.raw_text for item in current).strip(),
                normalized_text=" ".join(item.normalized_text for item in current).strip(),
                refined_text=" ".join(item.refined_text for item in current).strip(),
            )
        )

    return [unit for unit in units if unit.refined_text]


def build_chunks(transcript: str) -> list[TranscriptChunk]:
    units = split_transcript_units(transcript)
    if not units:
        return []

    chunks: list[TranscriptChunk] = []
    current_units: list[str] = []
    current_words = 0
    running_word = 0
    chunk_start_word = 0
    index = 0

    def flush() -> None:
        nonlocal current_units, current_words, running_word, chunk_start_word, index
        if not current_units:
            return
        primary_text = " ".join(unit.refined_text for unit in current_units).strip()
        raw_primary_text = " ".join(unit.raw_text for unit in current_units).strip()
        normalized_primary_text = " ".join(unit.normalized_text for unit in current_units).strip()
        overlap_text = ""
        raw_overlap_text = ""
        normalized_overlap_text = ""
        if chunks:
            overlap_text = last_words(chunks[-1].primary_text, CHUNK_OVERLAP_WORDS)
            raw_overlap_text = last_words(chunks[-1].raw_primary_text, CHUNK_OVERLAP_WORDS)
            normalized_overlap_text = last_words(chunks[-1].normalized_primary_text, CHUNK_OVERLAP_WORDS)
        chunk = TranscriptChunk(
            index=index,
            primary_text=primary_text,
            overlap_text=overlap_text,
            raw_primary_text=raw_primary_text,
            normalized_primary_text=normalized_primary_text,
            raw_overlap_text=raw_overlap_text,
            normalized_overlap_text=normalized_overlap_text,
            start_word=chunk_start_word,
            end_word=running_word,
            source_units=current_units[:],
        )
        chunks.append(chunk)
        index += 1
        current_units = []
        current_words = 0
        chunk_start_word = running_word

    for unit in units:
        unit_words = count_words(unit.refined_text)
        should_flush = False
        if current_units:
            if current_words >= CHUNK_MIN_WORDS and current_words + unit_words > CHUNK_MAX_WORDS:
                should_flush = True
            elif current_words >= CHUNK_TARGET_WORDS and topic_marker_score(unit.refined_text) > 0:
                should_flush = True

        if should_flush:
            flush()

        current_units.append(unit)
        current_words += unit_words
        running_word += unit_words

    flush()
    return rebalance_tail_chunks(chunks)


def rebalance_tail_chunks(chunks: list[TranscriptChunk]) -> list[TranscriptChunk]:
    if len(chunks) < 2:
        return chunks

    last_chunk = chunks[-1]
    if count_words(last_chunk.primary_text) >= TAIL_CHUNK_MIN_WORDS:
        return chunks

    previous_chunk = chunks[-2]
    combined_units = previous_chunk.source_units + last_chunk.source_units
    total_words = sum(count_words(unit.refined_text) for unit in combined_units)
    target_words = max(CHUNK_MIN_WORDS, total_words // 2)
    running_words = 0
    split_index = None

    for idx, unit in enumerate(combined_units[:-1], start=1):
        running_words += count_words(unit.refined_text)
        remaining_words = total_words - running_words
        if running_words >= target_words and remaining_words >= TAIL_CHUNK_MIN_WORDS:
            split_index = idx
            break

    if split_index is None:
        merged_text = " ".join(unit.refined_text for unit in combined_units).strip()
        merged_raw_text = " ".join(unit.raw_text for unit in combined_units).strip()
        merged_normalized_text = " ".join(unit.normalized_text for unit in combined_units).strip()
        rebalanced = chunks[:-2] + [
            TranscriptChunk(
                index=previous_chunk.index,
                primary_text=merged_text,
                overlap_text=previous_chunk.overlap_text,
                raw_primary_text=merged_raw_text,
                normalized_primary_text=merged_normalized_text,
                raw_overlap_text=previous_chunk.raw_overlap_text,
                normalized_overlap_text=previous_chunk.normalized_overlap_text,
                start_word=previous_chunk.start_word,
                end_word=last_chunk.end_word,
                source_units=combined_units,
            )
        ]
    else:
        first_units = combined_units[:split_index]
        second_units = combined_units[split_index:]
        first_text = " ".join(unit.refined_text for unit in first_units).strip()
        second_text = " ".join(unit.refined_text for unit in second_units).strip()
        first_raw_text = " ".join(unit.raw_text for unit in first_units).strip()
        second_raw_text = " ".join(unit.raw_text for unit in second_units).strip()
        first_normalized_text = " ".join(unit.normalized_text for unit in first_units).strip()
        second_normalized_text = " ".join(unit.normalized_text for unit in second_units).strip()
        first_word_count = count_words(first_text)
        rebalanced = chunks[:-2] + [
            TranscriptChunk(
                index=previous_chunk.index,
                primary_text=first_text,
                overlap_text=previous_chunk.overlap_text,
                raw_primary_text=first_raw_text,
                normalized_primary_text=first_normalized_text,
                raw_overlap_text=previous_chunk.raw_overlap_text,
                normalized_overlap_text=previous_chunk.normalized_overlap_text,
                start_word=previous_chunk.start_word,
                end_word=previous_chunk.start_word + first_word_count,
                source_units=first_units,
            ),
            TranscriptChunk(
                index=last_chunk.index,
                primary_text=second_text,
                overlap_text=last_words(first_text, CHUNK_OVERLAP_WORDS),
                raw_primary_text=second_raw_text,
                normalized_primary_text=second_normalized_text,
                raw_overlap_text=last_words(first_raw_text, CHUNK_OVERLAP_WORDS),
                normalized_overlap_text=last_words(first_normalized_text, CHUNK_OVERLAP_WORDS),
                start_word=previous_chunk.start_word + first_word_count,
                end_word=last_chunk.end_word,
                source_units=second_units,
            ),
        ]

    normalized_chunks: list[TranscriptChunk] = []
    for idx, chunk in enumerate(rebalanced):
        overlap_text = last_words(normalized_chunks[-1].primary_text, CHUNK_OVERLAP_WORDS) if normalized_chunks else ""
        raw_overlap_text = last_words(normalized_chunks[-1].raw_primary_text, CHUNK_OVERLAP_WORDS) if normalized_chunks else ""
        normalized_overlap_text = (
            last_words(normalized_chunks[-1].normalized_primary_text, CHUNK_OVERLAP_WORDS)
            if normalized_chunks
            else ""
        )
        normalized_chunks.append(
            TranscriptChunk(
                index=idx,
                primary_text=chunk.primary_text,
                overlap_text=overlap_text,
                raw_primary_text=chunk.raw_primary_text,
                normalized_primary_text=chunk.normalized_primary_text,
                raw_overlap_text=raw_overlap_text,
                normalized_overlap_text=normalized_overlap_text,
                start_word=chunk.start_word,
                end_word=chunk.end_word,
                source_units=chunk.source_units,
            )
        )

    return normalized_chunks


def sanitize_heading(text: str, fallback: str) -> str:
    heading = clean_text(text).strip("#> -*")
    return heading or fallback


def extract_json_payload(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model response did not contain a JSON object.")
    return json.loads(stripped[start : end + 1])


def parse_retry_delay_seconds(exc: Exception) -> float:
    message = str(exc)
    match = RETRY_DELAY_PATTERN.search(message)
    if match:
        try:
            return max(float(match.group(1)), 1.0)
        except ValueError:
            pass
    return DEFAULT_RETRY_DELAY_SECONDS


def is_hard_quota_exhaustion(exc: Exception) -> bool:
    message = str(exc).lower()
    quota_markers = (
        "quota exhausted",
        "quota exceeded",
        "exceeded your current quota",
        "resource has been exhausted",
        "daily limit exceeded",
        "daily quota",
        "check quota",
        "insufficient quota",
    )
    return any(marker in message for marker in quota_markers)


def is_retryable_gemini_error(exc: Exception) -> bool:
    return isinstance(exc, (ResourceExhausted, TooManyRequests)) and not is_hard_quota_exhaustion(exc)


def build_no_model_document(video_title: str, normalized_transcript: str) -> str:
    lines = [
        f"# {clean_text(video_title)}",
        "",
        "> Key Thesis: Not generated because --skip-model was used.",
        "",
        "## Normalized Transcript",
        normalized_transcript,
        "",
    ]
    return "\n".join(lines)


async def repair_json_payload(
    model_name: str,
    semaphore: asyncio.Semaphore,
    raw_text: str,
) -> dict[str, Any]:
    repair_prompt = f"""Repair this malformed JSON-like output into valid JSON.

<malformed_output>
{raw_text}
</malformed_output>
"""
    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=JSON_REPAIR_SYSTEM_INSTRUCTIONS,
        generation_config={"temperature": 0.0},
    )
    async with semaphore:
        response = await asyncio.to_thread(model.generate_content, repair_prompt)
    repaired_text = getattr(response, "text", "") or ""
    return extract_json_payload(repaired_text)


def build_previous_context(chunk_results: list[ChunkResult]) -> dict[str, Any]:
    if not chunk_results:
        return {
            "prior_headings": [],
            "covered_points": [],
            "last_transition": "",
        }

    last_chunk = chunk_results[-1]
    return {
        "prior_headings": [chunk.suggested_heading for chunk in chunk_results],
        "covered_points": last_chunk.covered_points[:5],
        "last_transition": last_chunk.transition_out,
    }


def build_chunk_prompt(
    video_title: str,
    channel_name: str,
    chunk: TranscriptChunk,
    previous_context: dict[str, Any],
    strict_retry: bool,
    is_final_chunk: bool,
) -> str:
    retry_instruction = ""
    if strict_retry:
        retry_instruction = """
This is a high-fidelity retry because the prior output compressed the source too aggressively.
- Stay closer to the original sentence density.
- Preserve key numbers, examples, and punchy wording.
- If in doubt, keep the speaker's original sentence structure.
"""

    final_chunk_instruction = ""
    if is_final_chunk:
        final_chunk_instruction = """
This is the final transcript chunk.
- Do not treat that as permission to summarize or conclude.
- Only produce a conclusion if the speaker actually concludes here.
- Preserve closing examples, slogans, numbers, and technical references exactly as stated.
- Do not invent a cleaner ending than the transcript provides.
"""

    return f"""Refine one transcript chunk into local article prose.

{retry_instruction}
{final_chunk_instruction}
Return strict JSON with this schema:
{{
  "suggested_heading": "short h2 title",
  "refined_markdown": "paragraphs and bullets only, no H1/H2/H3 headings",
  "covered_points": ["3 to 6 concise factual bullets from this chunk"],
  "transition_out": "one short sentence setting up the next chunk, or empty string"
}}

<video_metadata>
  <title>{clean_text(video_title)}</title>
  <channel>{clean_text(channel_name)}</channel>
  <chunk_index>{chunk.index}</chunk_index>
</video_metadata>

<previous_context>
{json.dumps(previous_context, ensure_ascii=True)}
</previous_context>

<overlap_context>
{chunk.overlap_text}
</overlap_context>

<primary_chunk>
{chunk.primary_text}
</primary_chunk>
"""


def build_aggregator_prompt(
    video_title: str,
    channel_name: str,
    chunk_results: list[ChunkResult],
) -> str:
    sections = [
        {
            "index": chunk.index,
            "suggested_heading": chunk.suggested_heading,
            "covered_points": chunk.covered_points,
            "transition_out": chunk.transition_out,
            "opening_sentence": first_sentence(chunk.refined_markdown),
            "closing_sentence": last_sentence(chunk.refined_markdown),
        }
        for chunk in chunk_results
    ]
    return f"""Coordinate the final article structure without rewriting body prose.

Return strict JSON with this schema:
{{
  "key_thesis": "1-2 sentences in the speaker's direct language",
  "sections": [
    {{
      "index": 0,
      "final_heading": "normalized h2 heading",
      "transition_in": "optional short transition sentence"
    }}
  ]
}}

<video_metadata>
  <title>{clean_text(video_title)}</title>
  <channel>{clean_text(channel_name)}</channel>
</video_metadata>

<section_summaries>
{json.dumps(sections, indent=2, ensure_ascii=True)}
</section_summaries>
"""


def fallback_aggregate(chunk_results: list[ChunkResult]) -> dict[str, Any]:
    seen_points: list[str] = []
    for chunk in chunk_results:
        for point in chunk.covered_points:
            cleaned = clean_text(point)
            if cleaned and cleaned not in seen_points:
                seen_points.append(cleaned)
    return {
        "key_thesis": seen_points[0] if seen_points else "",
        "sections": [
            {
                "index": chunk.index,
                "final_heading": chunk.suggested_heading,
                "transition_in": "",
            }
            for chunk in chunk_results
        ],
    }


def stitch_document(
    video_title: str,
    aggregate_data: dict[str, Any],
    chunk_results: list[ChunkResult],
) -> str:
    section_map = {
        int(section.get("index", idx)): section
        for idx, section in enumerate(aggregate_data.get("sections", []))
    }
    assembled_sections: list[dict[str, str]] = []

    for chunk in chunk_results:
        section_meta = section_map.get(chunk.index, {})
        final_heading = sanitize_heading(
            str(section_meta.get("final_heading", chunk.suggested_heading)),
            fallback=chunk.suggested_heading,
        )
        transition_in = clean_text(str(section_meta.get("transition_in") or ""))
        body_parts = []
        if transition_in:
            body_parts.append(transition_in)
        body_parts.append(chunk.refined_markdown.strip())
        body = "\n\n".join(part for part in body_parts if part)

        if assembled_sections and assembled_sections[-1]["heading"].lower() == final_heading.lower():
            assembled_sections[-1]["body"] = f"{assembled_sections[-1]['body']}\n\n{body}".strip()
        else:
            assembled_sections.append({"heading": final_heading, "body": body})

    lines = [f"# {clean_text(video_title)}", ""]
    key_thesis = clean_text(str(aggregate_data.get("key_thesis", "")))
    if key_thesis:
        lines.append(f"> Key Thesis: {key_thesis}")
        lines.append("")

    for section in assembled_sections:
        lines.append(f"## {section['heading']}")
        lines.append(section["body"])
        lines.append("")

    takeaways: list[str] = []
    for chunk in chunk_results:
        for point in chunk.covered_points:
            cleaned = clean_text(point)
            if cleaned and cleaned not in takeaways:
                takeaways.append(cleaned)
    if takeaways:
        lines.append("## Key Takeaways")
        for takeaway in takeaways[:8]:
            lines.append(f"- {takeaway}")

    return "\n".join(lines).strip() + "\n"


def _extract_info(url: str, backlog_depth: int) -> dict[str, Any]:
    ydl_opts = {
        "extract_flat": "in_playlist",
        "quiet": True,
        "skip_download": True,
        "playlistend": backlog_depth,
    }

    with YoutubeDL(ydl_opts) as ydl:
        return ydl.extract_info(url, download=False)


def _looks_like_video_entry(entry: dict[str, Any]) -> bool:
    video_id = entry.get("id") or ""
    webpage_url = entry.get("webpage_url") or entry.get("url") or ""
    return (
        entry.get("_type") != "playlist"
        and len(video_id) == 11
        and ("watch?v=" in webpage_url or webpage_url.startswith("https://youtu.be/"))
    )


def _collect_video_entries(info: dict[str, Any], backlog_depth: int, depth: int = 0) -> list[dict[str, Any]]:
    if depth > 2:
        return []

    entries = info.get("entries") or []
    videos: list[dict[str, Any]] = []

    for entry in entries:
        if not entry:
            continue

        if _looks_like_video_entry(entry):
            videos.append(entry)
        elif entry.get("_type") == "playlist" and entry.get("webpage_url"):
            nested_info = _extract_info(entry["webpage_url"], backlog_depth)
            videos.extend(_collect_video_entries(nested_info, backlog_depth, depth + 1))

        if len(videos) >= backlog_depth:
            break

    return videos[:backlog_depth]


def fetch_recent_videos(source_url: str, backlog_depth: int) -> list[dict[str, Any]]:
    info = _extract_info(source_url, backlog_depth)
    entries = _collect_video_entries(info, backlog_depth)

    videos: list[dict[str, Any]] = []

    for entry in entries:
        video_id = entry.get("id")
        if not video_id:
            continue
        videos.append(
            {
                "id": video_id,
                "title": entry.get("title") or video_id,
                "channel": entry.get("channel") or entry.get("uploader") or "Unknown Channel",
                "webpage_url": entry.get("url") or entry.get("webpage_url") or f"https://www.youtube.com/watch?v={video_id}",
            }
        )

    return videos


def fetch_transcript(video_id: str, languages: list[str]) -> str:
    transcript = YouTubeTranscriptApi().fetch(video_id, languages=languages)
    combined = "\n".join(
        clean_text(getattr(item, "text", ""))
        for item in transcript
        if getattr(item, "text", "")
    )
    return clean_text(combined)


async def generate_json(
    model_name: str,
    system_instruction: str,
    temperature: float,
    semaphore: asyncio.Semaphore,
    prompt: str,
) -> dict[str, Any]:
    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=system_instruction,
        generation_config={"temperature": temperature},
    )
    last_exception: Exception | None = None

    for attempt in range(1, MAX_GEMINI_RETRIES + 1):
        try:
            async with semaphore:
                response = await asyncio.to_thread(model.generate_content, prompt)
            text = getattr(response, "text", "") or ""
            try:
                return extract_json_payload(text)
            except Exception:
                logging.warning("Model returned malformed JSON; attempting repair")
                return await repair_json_payload(model_name=model_name, semaphore=semaphore, raw_text=text)
        except Exception as exc:
            last_exception = exc
            if not is_retryable_gemini_error(exc) or attempt == MAX_GEMINI_RETRIES:
                if is_hard_quota_exhaustion(exc):
                    logging.warning("Gemini quota appears exhausted; failing fast without retry")
                    raise HardQuotaExhaustedError(str(exc)) from exc
                raise
            retry_delay = parse_retry_delay_seconds(exc)
            logging.warning(
                "Gemini rate limit on attempt %s/%s for model %s; backing off for %.1fs",
                attempt,
                MAX_GEMINI_RETRIES,
                model_name,
                retry_delay,
            )
            await asyncio.sleep(retry_delay)

    assert last_exception is not None
    raise last_exception


async def refine_chunk(
    model_name: str,
    semaphore: asyncio.Semaphore,
    video_title: str,
    channel_name: str,
    chunk: TranscriptChunk,
    previous_context: dict[str, Any],
    is_final_chunk: bool,
) -> ChunkResult:
    input_words = count_words(chunk.primary_text)
    attempts = [
        (False, DEFAULT_GEMINI_TEMPERATURE),
        (True, RETRY_GEMINI_TEMPERATURE),
    ]

    for attempt_index, (strict_retry, temperature) in enumerate(attempts):
        prompt = build_chunk_prompt(
            video_title=video_title,
            channel_name=channel_name,
            chunk=chunk,
            previous_context=previous_context,
            strict_retry=strict_retry,
            is_final_chunk=is_final_chunk,
        )
        payload = await generate_json(
            model_name=model_name,
            system_instruction=CHUNK_SYSTEM_INSTRUCTIONS,
            temperature=temperature,
            semaphore=semaphore,
            prompt=prompt,
        )
        refined_markdown = str(payload.get("refined_markdown", "")).strip()
        if not refined_markdown:
            raise ValueError(f"Chunk {chunk.index} returned empty refined_markdown.")

        output_words = count_words(refined_markdown)
        compression_drop = 0.0 if input_words == 0 else (input_words - output_words) / input_words
        result = ChunkResult(
            index=chunk.index,
            suggested_heading=sanitize_heading(
                str(payload.get("suggested_heading", f"Section {chunk.index + 1}")),
                fallback=f"Section {chunk.index + 1}",
            ),
            refined_markdown=refined_markdown,
            covered_points=[
                clean_text(str(point))
                for point in payload.get("covered_points", [])
                if clean_text(str(point))
            ][:6],
            transition_out=clean_text(str(payload.get("transition_out", ""))),
            input_words=input_words,
            output_words=output_words,
            compression_drop=compression_drop,
            retried=strict_retry,
        )

        if compression_drop <= CHUNK_COMPRESSION_THRESHOLD or attempt_index == len(attempts) - 1:
            return result

        logging.warning(
            "Chunk %s compressed by %.1f%%; retrying with stricter literalness",
            chunk.index,
            compression_drop * 100,
        )

    raise RuntimeError(f"Chunk {chunk.index} could not be refined.")


async def aggregate_document(
    model_name: str,
    semaphore: asyncio.Semaphore,
    video_title: str,
    channel_name: str,
    chunk_results: list[ChunkResult],
) -> dict[str, Any]:
    prompt = build_aggregator_prompt(
        video_title=video_title,
        channel_name=channel_name,
        chunk_results=chunk_results,
    )
    try:
        payload = await generate_json(
            model_name=model_name,
            system_instruction=AGGREGATOR_SYSTEM_INSTRUCTIONS,
            temperature=RETRY_GEMINI_TEMPERATURE,
            semaphore=semaphore,
            prompt=prompt,
        )
    except Exception:
        logging.exception("Aggregator pass failed; falling back to deterministic assembly")
        return fallback_aggregate(chunk_results)

    if "sections" not in payload:
        return fallback_aggregate(chunk_results)
    return payload


async def process_video(
    source: SourceConfig,
    video: dict[str, Any],
    source_paths: SourcePaths,
    languages: list[str],
    model_name: str,
    gemini_semaphore: asyncio.Semaphore | None,
    skip_model: bool,
) -> tuple[str, bool]:
    video_id = video["id"]
    title = video["title"]
    channel = video["channel"]

    logging.info("source_id=%s processing video_id=%s title=%s", source.id, video_id, title)

    try:
        transcript = await asyncio.to_thread(fetch_transcript, video_id, languages)
    except (NoTranscriptFound, TranscriptsDisabled) as exc:
        logging.warning("source_id=%s transcript unavailable for %s: %s", source.id, video_id, exc)
        return video_id, False
    except Exception as exc:
        logging.exception("source_id=%s transcript fetch failed for %s: %s", source.id, video_id, exc)
        return video_id, False

    if not transcript:
        logging.warning("source_id=%s transcript empty after sanitization for %s", source.id, video_id)
        return video_id, False

    normalized_transcript = normalize_transcript_for_reading(transcript)
    raw_path = source_paths.debug_dir / f"{video_id}_raw.txt"
    normalized_path = source_paths.debug_dir / f"{video_id}_normalized.txt"
    await asyncio.to_thread(write_text, raw_path, transcript)
    await asyncio.to_thread(write_text, normalized_path, normalized_transcript)

    chunks = build_chunks(transcript)
    if not chunks:
        logging.warning("source_id=%s chunking produced no content for %s", source.id, video_id)
        return video_id, False

    chunk_results: list[ChunkResult] = []
    chunk_debug: list[dict[str, Any]] = []
    chunks_path = source_paths.debug_dir / f"{video_id}_chunks.json"
    metrics_path = source_paths.debug_dir / f"{video_id}_chunk_metrics.json"
    aggregate_path = source_paths.debug_dir / f"{video_id}_aggregate.json"
    error_path = source_paths.debug_dir / f"{video_id}_error.json"

    await asyncio.to_thread(
        write_json,
        chunks_path,
        {
            "source_id": source.id,
            "source_url": source.url,
            "video_id": video_id,
            "video_title": title,
            "chunks": [
                {
                    "index": chunk.index,
                    "start_word": chunk.start_word,
                    "end_word": chunk.end_word,
                    "overlap_text": chunk.overlap_text,
                    "raw_overlap_text": chunk.raw_overlap_text,
                    "normalized_overlap_text": chunk.normalized_overlap_text,
                    "primary_text": chunk.primary_text,
                    "raw_primary_text": chunk.raw_primary_text,
                    "normalized_primary_text": chunk.normalized_primary_text,
                    "source_units": [
                        {
                            "raw_text": unit.raw_text,
                            "normalized_text": unit.normalized_text,
                            "refined_text": unit.refined_text,
                        }
                        for unit in chunk.source_units
                    ],
                }
                for chunk in chunks
            ],
        },
    )

    for chunk in chunks:
        chunk_debug.append(
            {
                "index": chunk.index,
                "start_word": chunk.start_word,
                "end_word": chunk.end_word,
                "overlap_word_count": count_words(chunk.overlap_text),
                "input_words": count_words(chunk.primary_text),
                "output_words": count_words(chunk.primary_text),
                "compression_drop": 0.0,
                "retried": False,
                "mode": "skip-model" if skip_model else "gemini",
                "heading": "",
                "covered_points": [],
                "transition_out": "",
            }
        )

    try:
        if skip_model:
            aggregate_data = {
                "source_id": source.id,
                "source_url": source.url,
                "video_id": video_id,
                "mode": "skip-model",
                "key_thesis": "",
                "sections": [],
            }
            markdown = build_no_model_document(video_title=title, normalized_transcript=normalized_transcript)
        else:
            assert gemini_semaphore is not None
            for chunk_index, chunk in enumerate(chunks):
                previous_context = build_previous_context(chunk_results)
                result = await refine_chunk(
                    model_name=model_name,
                    semaphore=gemini_semaphore,
                    video_title=title,
                    channel_name=channel,
                    chunk=chunk,
                    previous_context=previous_context,
                    is_final_chunk=chunk_index == len(chunks) - 1,
                )
                chunk_results.append(result)
                chunk_debug[chunk_index] = {
                    "index": chunk.index,
                    "start_word": chunk.start_word,
                    "end_word": chunk.end_word,
                    "overlap_word_count": count_words(chunk.overlap_text),
                    "input_words": result.input_words,
                    "output_words": result.output_words,
                    "compression_drop": round(result.compression_drop, 4),
                    "retried": result.retried,
                    "mode": "gemini",
                    "heading": result.suggested_heading,
                    "covered_points": result.covered_points,
                    "transition_out": result.transition_out,
                }

            aggregate_data = await aggregate_document(
                model_name=model_name,
                semaphore=gemini_semaphore,
                video_title=title,
                channel_name=channel,
                chunk_results=chunk_results,
            )
            aggregate_data.update(
                {
                    "source_id": source.id,
                    "source_url": source.url,
                    "video_id": video_id,
                    "mode": "gemini",
                }
            )
            markdown = stitch_document(
                video_title=title,
                aggregate_data=aggregate_data,
                chunk_results=chunk_results,
            )
    except HardQuotaExhaustedError as exc:
        await asyncio.to_thread(
            write_json,
            error_path,
            {
                "source_id": source.id,
                "source_url": source.url,
                "video_id": video_id,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "retryable_rate_limit": False,
                "hard_quota_exhaustion": True,
                "partial_chunk_count": len(chunk_results),
            },
        )
        await asyncio.to_thread(
            write_json,
            metrics_path,
            {
                "source_id": source.id,
                "source_url": source.url,
                "video_id": video_id,
                "mode": "skip-model" if skip_model else "gemini",
                "chunks": chunk_debug,
            },
        )
        raise
    except Exception as exc:
        await asyncio.to_thread(
            write_json,
            metrics_path,
            {
                "source_id": source.id,
                "source_url": source.url,
                "video_id": video_id,
                "mode": "skip-model" if skip_model else "gemini",
                "chunks": chunk_debug,
            },
        )
        await asyncio.to_thread(
            write_json,
            error_path,
            {
                "source_id": source.id,
                "source_url": source.url,
                "video_id": video_id,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "retryable_rate_limit": is_retryable_gemini_error(exc),
                "hard_quota_exhaustion": is_hard_quota_exhaustion(exc),
                "partial_chunk_count": len(chunk_debug),
            },
        )
        logging.exception("source_id=%s transform failed for %s: %s", source.id, video_id, exc)
        return video_id, False

    if not markdown:
        logging.warning("source_id=%s transform returned empty output for %s", source.id, video_id)
        return video_id, False

    output_path = source_paths.output_dir / f"{video_id}.md"
    await asyncio.to_thread(write_text, output_path, markdown)
    await asyncio.to_thread(
        write_json,
        metrics_path,
        {
            "source_id": source.id,
            "source_url": source.url,
            "video_id": video_id,
            "mode": "skip-model" if skip_model else "gemini",
            "chunks": chunk_debug,
        },
    )
    await asyncio.to_thread(write_json, aggregate_path, aggregate_data)
    logging.info("source_id=%s wrote output for %s to %s", source.id, video_id, output_path)
    return video_id, True


async def process_source(
    source: SourceConfig,
    paths: Paths,
    languages: list[str],
    model_name: str,
    gemini_semaphore: asyncio.Semaphore | None,
    state: dict[str, Any],
    skip_model: bool,
) -> tuple[str, bool]:
    source_paths = build_source_paths(paths, source)
    source_state = get_source_state(state, source)
    processed_video_ids = set(source_state.get("processed_video_ids", []))

    try:
        recent_videos = await asyncio.to_thread(fetch_recent_videos, source.url, source.backlog_depth)
    except Exception as exc:
        logging.exception("source_id=%s failed to fetch source metadata: %s", source.id, exc)
        source_state["last_run"] = utc_now_iso()
        save_state(paths.state_file, state)
        return source.id, False

    pending_videos = [video for video in recent_videos if video["id"] not in processed_video_ids]
    logging.info(
        "source_id=%s found %s recent videos, %s pending after state filter",
        source.id,
        len(recent_videos),
        len(pending_videos),
    )

    if not pending_videos:
        source_state["last_run"] = utc_now_iso()
        save_state(paths.state_file, state)
        logging.info("source_id=%s no new videos to process", source.id)
        return source.id, True

    tasks = [
        process_video(
            source=source,
            video=video,
            source_paths=source_paths,
            languages=languages,
            model_name=model_name,
            gemini_semaphore=gemini_semaphore,
            skip_model=skip_model,
        )
        for video in pending_videos
    ]
    results = await asyncio.gather(*tasks)

    successful_video_ids = [video_id for video_id, ok in results if ok]
    if successful_video_ids:
        updated = list(dict.fromkeys([*successful_video_ids, *source_state.get("processed_video_ids", [])]))
        source_state["processed_video_ids"] = updated

    source_state["last_run"] = utc_now_iso()
    save_state(paths.state_file, state)

    failures = [video_id for video_id, ok in results if not ok]
    if failures:
        logging.warning("source_id=%s completed with failures for: %s", source.id, ", ".join(failures))
        return source.id, False

    logging.info("source_id=%s completed successfully for %s videos", source.id, len(successful_video_ids))
    return source.id, True


async def async_main() -> int:
    load_dotenv()
    args = parse_args()
    paths = build_paths(args)
    configure_logging(paths.logs_dir)

    transcript_languages = normalize_languages(args.transcript_languages)
    try:
        sources = load_sources(paths, args)
    except Exception as exc:
        logging.exception("Failed to load source configuration: %s", exc)
        return 2

    if not sources:
        logging.error("No enabled sources configured.")
        return 2

    gemini_semaphore: asyncio.Semaphore | None = None
    if not args.skip_model:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            secret_path = os.getenv("GEMINI_API_KEY_FILE", DEFAULT_GEMINI_API_KEY_SECRET_PATH).strip()
            api_key = load_secret_from_file(secret_path)
        if not api_key:
            logging.error(
                "Missing Gemini API key. Set GEMINI_API_KEY or mount a secret via GEMINI_API_KEY_FILE."
            )
            return 2
        genai.configure(api_key=api_key)
        gemini_semaphore = asyncio.Semaphore(max(1, args.gemini_concurrency))

    state = load_state(paths.state_file)
    overall_failures: list[str] = []

    for source in sources:
        try:
            _, ok = await process_source(
                source=source,
                paths=paths,
                languages=transcript_languages,
                model_name=args.gemini_model,
                gemini_semaphore=gemini_semaphore,
                state=state,
                skip_model=args.skip_model,
            )
        except HardQuotaExhaustedError:
            logging.error("Gemini quota exhausted; aborting remaining sources.")
            save_state(paths.state_file, state)
            return 1
        if not ok:
            overall_failures.append(source.id)

    if overall_failures:
        logging.warning("Completed with source failures for: %s", ", ".join(overall_failures))
        return 1

    logging.info("Completed successfully for %s sources.", len(sources))
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(async_main()))


if __name__ == "__main__":
    main()
