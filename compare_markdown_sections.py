import argparse
import re
import sys
from pathlib import Path


HEADING_PATTERN = re.compile(r"^(##+)\s+(.*)$")
WORD_PATTERN = re.compile(r"\b\w+\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a raw transcript against generated Markdown and flag large content shrinkage."
    )
    parser.add_argument("raw_transcript", help="Path to the raw transcript text file.")
    parser.add_argument("markdown_output", help="Path to the generated Markdown file.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Flag when Markdown word count drops by more than this fraction. Default: 0.60",
    )
    return parser.parse_args()


def count_words(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def extract_markdown_sections(path: Path) -> list[dict[str, object]]:
    sections: list[dict[str, object]] = []
    current_h2_title: str | None = None
    current_h2_lines: list[str] = []
    current_h3_title: str | None = None
    current_h3_lines: list[str] = []

    def flush_h3() -> None:
        nonlocal current_h3_title, current_h3_lines, current_h2_lines
        if current_h3_title is None:
            return
        h3_content = "\n".join(current_h3_lines).strip()
        if h3_content:
            current_h2_lines.append(f"### {current_h3_title}")
            current_h2_lines.append(h3_content)
        else:
            current_h2_lines.append(f"### {current_h3_title}")
        current_h3_title = None
        current_h3_lines = []

    def flush_h2() -> None:
        nonlocal current_h2_title, current_h2_lines
        flush_h3()
        if current_h2_title is None:
            return
        content = "\n".join(current_h2_lines).strip()
        sections.append(
            {
                "title": current_h2_title,
                "content": content,
                "words": count_words(content),
            }
        )
        current_h2_title = None
        current_h2_lines = []

    for line in path.read_text(encoding="utf-8").splitlines():
        match = HEADING_PATTERN.match(line)
        if match:
            heading_level = len(match.group(1))
            heading_title = match.group(2).strip()

            if heading_level == 2:
                flush_h2()
                current_h2_title = heading_title
                current_h2_lines = []
                current_h3_title = None
                current_h3_lines = []
            elif heading_level >= 3:
                if current_h2_title is None:
                    continue
                flush_h3()
                current_h3_title = heading_title
                current_h3_lines = []
            continue

        if current_h3_title is not None:
            current_h3_lines.append(line)
        elif current_h2_title is not None:
            current_h2_lines.append(line)

    flush_h2()
    return sections


def split_raw_transcript(raw_text: str, parts: int) -> list[str]:
    words = raw_text.split()
    if not words or parts <= 0:
        return []

    chunk_size = max(1, len(words) // parts)
    chunks: list[str] = []

    for index in range(parts):
        start = index * chunk_size
        end = len(words) if index == parts - 1 else min(len(words), (index + 1) * chunk_size)
        chunks.append(" ".join(words[start:end]))

    return chunks


def main() -> int:
    args = parse_args()
    raw_path = Path(args.raw_transcript)
    markdown_path = Path(args.markdown_output)

    if not raw_path.exists():
        print(f"Missing raw transcript: {raw_path}", file=sys.stderr)
        return 2
    if not markdown_path.exists():
        print(f"Missing Markdown output: {markdown_path}", file=sys.stderr)
        return 2

    raw_text = raw_path.read_text(encoding="utf-8").strip()
    raw_word_count = count_words(raw_text)
    markdown_sections = extract_markdown_sections(markdown_path)

    if not markdown_sections:
        print("No Markdown sections found.", file=sys.stderr)
        return 2

    raw_chunks = split_raw_transcript(raw_text, len(markdown_sections))
    flagged = False

    print(f"Raw transcript words: {raw_word_count}")
    print(f"Markdown sections: {len(markdown_sections)}")

    for index, section in enumerate(markdown_sections):
        raw_chunk = raw_chunks[index] if index < len(raw_chunks) else ""
        raw_words = count_words(raw_chunk)
        markdown_words = int(section["words"])

        if raw_words == 0:
            continue

        drop_fraction = (raw_words - markdown_words) / raw_words
        status = "OK"
        if drop_fraction > args.threshold:
            status = "FLAGGED"
            flagged = True

        print(
            f"{status}: {section['title']} | raw={raw_words} markdown={markdown_words} "
            f"drop={drop_fraction:.1%}"
        )

    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
