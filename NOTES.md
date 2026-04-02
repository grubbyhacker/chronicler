# Chronicler Notes

## Current State
- Core orchestrator is in [main.py](/home/roger/src/sources/main.py).
- Raw transcript vs. markdown compression checker is in [compare_markdown_sections.py](/home/roger/src/sources/compare_markdown_sections.py).
- Main runtime directories in use:
  - [output](/home/roger/src/sources/output)
  - [debug](/home/roger/src/sources/debug)
  - [config](/home/roger/src/sources/config)
  - [logs](/home/roger/src/sources/logs)

## Implemented Pipeline
- Load one or more configured YouTube sources from `sources.json`.
- Extract recent videos from a YouTube source with `yt-dlp`.
- Fetch transcript with `youtube-transcript-api`.
- Save raw transcript to `debug/{source_id}/{video_id}_raw.txt`.
- Save normalized transcript to `debug/{source_id}/{video_id}_normalized.txt`.
- Chunk transcript structurally first, then apply overlap context.
- Process chunks sequentially with:
  - previous-context handoff
  - chunk-level compression checks
  - high-fidelity retry on over-compression
- Aggregate only headings/transitions/key thesis.
- Build `Key Takeaways` deterministically from chunk `covered_points`.
- Save final markdown to `output/{source_id}/{video_id}.md`.
- Optional `--skip-model` mode skips Gemini and writes a deterministic transcript-based Markdown output for partial pipeline testing.

## Prompt / Model Notes
- Active default Gemini model is `models/gemini-2.5-flash`.
- Prompt is verbatim-first.
- Explicit preservation rules were added for:
  - numerical metrics
  - dollar amounts
  - named technical references
- Prompt states that user value comes from literal technical accuracy, not brevity.

## Tail Chunk Handling
- Tiny final chunks are rebalanced or merged.
- Final chunk gets a special prompt mode:
  - do not summarize just because it is the last chunk
  - preserve closing slogans, numbers, and technical references
  - only conclude if the speaker actually concludes

## Debug Artifacts
- Successful or partial chunk runs can write:
  - `debug/{source_id}/{video_id}_raw.txt`
  - `debug/{source_id}/{video_id}_normalized.txt`
  - `debug/{source_id}/{video_id}_chunks.json`
  - `debug/{source_id}/{video_id}_chunk_metrics.json`
  - `debug/{source_id}/{video_id}_aggregate.json`
  - `debug/{source_id}/{video_id}_error.json`

## Known Issues / Follow-Ups
- Gemini still tends to compress more than desired, though chunking improved it materially.
- The final output has not yet been fully revalidated after the latest tail-chunk tightening because Gemini free-tier quota was exhausted.
- Gemini malformed JSON is now repaired through a JSON-repair pass, but this path could still use live validation.
- The code currently uses `google.generativeai`, which emits deprecation warnings. Migrating to the newer SDK is a future cleanup task.
- Local environment is Python `3.10.12`; target spec said `3.12+`. Dockerfile uses Python 3.12, but local WSL environment has not been upgraded.

## 429 / Quota Handling
- Short-lived `429` / rate-limit errors are treated as retryable.
- Obvious hard quota exhaustion now fails fast instead of consuming the full retry budget.
- Retry delay is parsed from Gemini’s response text when present.
- Bounded retries are implemented.
- If retries fail:
  - the video is not marked processed
  - partial debug artifacts are persisted
  - failure is logged and surfaced cleanly
- Deferred cleanup choices after source-control checkpoint:
  - classify retryable rate limits vs. daily/project quota exhaustion more explicitly
  - attach structured reason codes to Gemini failures
  - consider centralizing provider retry/governance policy instead of embedding it in app logic

## Sandbox / Tooling Notes
- Network access was required for:
  - `pip install`
  - live YouTube transcript fetches
  - Gemini API calls
- Temporary rerun directories were cleaned up.
- Remaining directories are just the main project directories plus source files.

## Suggested Next Steps
- Re-run one bounded end-to-end test after Gemini quota resets.
- Inspect whether latest tail-chunk logic reduces final-section compression.
- If needed, tighten chunk retry further:
  - lower retry temperature more
  - add sentence-retention constraints
  - add deterministic fallback for chunk coverage extraction
