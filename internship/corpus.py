"""Load the markdown corpus (data/corpus/rules and data/corpus/jobs) and cut it into chunks.

Chunking strategy (justified in the report by the retrieval ablation):
1. Split each file on its markdown headings, so a chunk never mixes two rules.
2. If a section is longer than `max_chars`, pack whole paragraphs into
   windows of at most `max_chars` characters (long paragraphs are cut on lines/words).
3. Prefix every chunk with its heading path ("Contrat d'apprentissage > Quel est le salaire de l'apprenti ?")
   so the embedding knows what the chunk is about.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

ATX_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass
class Chunk:
    id: str  # e.g. "rules/F16734#12"
    file: str  # e.g. "rules/F16734.md"
    headings: list = field(default_factory=list)  # heading path, outer -> inner
    text: str = ""  # the chunk body (without the heading prefix)

    @property
    def title(self):
        return " > ".join(self.headings) if self.headings else self.file

    @property
    def label(self):
        """Human readable source name used in citations."""
        return f"{self.file} | {self.title}"

    def embed_text(self):
        return f"{self.title}\n{self.text}"


def _clean_heading(text):
    return text.strip().strip("*").strip()


def split_sections(markdown):
    """Yield (heading_path, body_text) for every section of a markdown file.
    Handles '# Title' headings and 'Title' + '====' / '----' underline headings."""
    lines = markdown.splitlines()
    stack = []  # list of (level, title)
    body = []
    sections = []

    def flush():
        text = "\n".join(body).strip()
        if text:
            sections.append(([t for _, t in stack], text))
        body.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        level, title = None, None
        match = ATX_HEADING.match(line)
        if match:
            level, title = len(match.group(1)), match.group(2)
        elif line.strip() and not line.startswith("|") and re.fullmatch(r"=+\s*", nxt):
            level, title = 1, line
            i += 1
        elif line.strip() and not line.startswith(("|", "-")) and re.fullmatch(r"-{3,}\s*", nxt):
            level, title = 2, line
            i += 1
        if level is not None:
            flush()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, _clean_heading(title)))
        else:
            body.append(line)
        i += 1
    flush()
    return sections


def _split_long(text, max_chars):
    """Cut a too-long paragraph on line breaks, then on words."""
    pieces, current = [], ""
    for unit in re.split(r"(\n| )", text):
        if len(current) + len(unit) > max_chars and current.strip():
            pieces.append(current.strip())
            current = ""
        current += unit
    if current.strip():
        pieces.append(current.strip())
    return pieces


def pack_paragraphs(text, max_chars):
    """Group paragraphs into windows of at most max_chars characters."""
    paragraphs = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        paragraphs.extend(_split_long(para, max_chars) if len(para) > max_chars else [para])
    windows, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > max_chars:
            windows.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        windows.append(current)
    return windows


def load_chunks(corpus_dir, max_chars=800):
    """Read every .md file of the corpus folder and return a list of Chunk."""
    chunks = []
    root = Path(corpus_dir)
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root).as_posix()  # "rules/F16734.md"
        n = 0
        for headings, body in split_sections(path.read_text(encoding="utf-8")):
            for window in pack_paragraphs(body, max_chars):
                chunks.append(Chunk(id=f"{rel[:-3]}#{n}", file=rel, headings=headings, text=window))
                n += 1
    return chunks
