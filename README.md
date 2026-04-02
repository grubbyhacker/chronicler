# Chronicler

Chronicler fetches recent YouTube transcripts from one or more configured YouTube channels, preserves debug artifacts, and produces an AI-formatted Markdown output plus a deterministic normalized transcript artifact.

## What It Produces

- `output/{source_id}/{video_id}.md`
- `debug/{source_id}/{video_id}_raw.txt`
- `debug/{source_id}/{video_id}_normalized.txt`
- `debug/{source_id}/{video_id}_chunks.json`
- `debug/{source_id}/{video_id}_chunk_metrics.json`
- `debug/{source_id}/{video_id}_aggregate.json`
- `debug/{source_id}/{video_id}_error.json`

## Requirements

- Docker Desktop or a working Docker Engine
- Docker Compose
- A Gemini API key stored outside the repo at `~/.secrets/gemini_api_key.txt`

## Configuration

Copy [`.env.example`](/home/roger/src/sources/.env.example) to `.env` and set runtime values locally.

Edit [`sources.json`](/home/roger/src/sources/sources.json) to define the YouTube channels to process. Each source has:

- `id`
- `url`
- `enabled`
- `backlog_depth`

Important variables:

- `BACKLOG_DEPTH`
- `GEMINI_MODEL`
- `GEMINI_CONCURRENCY`
- `GEMINI_TEMPERATURE`
- `TRANSCRIPT_LANGUAGES`

The Gemini API key is not read from `.env` in the Docker workflow. Compose mounts it as a Docker secret from `~/.secrets/gemini_api_key.txt`.

`YOUTUBE_SOURCE_URL` remains available only as a one-off override for ad hoc runs.

## Common Commands

Build the container:

```bash
make docker-build
```

Run the pipeline:

```bash
make docker-run
```

Run without invoking Gemini:

```bash
make docker-run-no-model
```

Check the hardened container behavior:

```bash
make docker-verify
```

Show the CLI help inside Docker:

```bash
make docker-help
```

## Notes

- Runtime artifacts are intentionally not tracked in git.
- `sources.json` is tracked and is now the canonical source inventory.
- The current Gemini integration still uses `google.generativeai`, which is deprecated and should be migrated later.
- `NOTES.md` contains working project notes and deferred cleanup items.
