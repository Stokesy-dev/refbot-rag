import hashlib
import json
import re
import unicodedata
import tiktoken
from itertools import groupby
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

LAW_TITLES = {
    1: "The Field of Play",
    2: "The Ball",
    3: "The Players",
    4: "The Players' Equipment",
    5: "The Referee",
    6: "The Other Match Officials",
    7: "The Duration of the Match",
    8: "The Start and Restart of Play",
    9: "The Ball in and out of Play",
    10: "Determining the Outcome of a Match",
    11: "Offside",
    12: "Fouls and Misconduct",
    13: "Free Kicks",
    14: "The Penalty Kick",
    15: "The Throw-in",
    16: "The Goal Kick",
    17: "The Corner Kick",
}

def count_tokens(text: str) -> int:
    """Counts the number of tokens in a text string using tiktoken."""
    encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))

def parse_document_to_lines(pages: list[dict], *, edition="2024/25") -> list[dict]:
    """
    Parses the pages list into structured lines with metadata.
    Detects Law transitions and numbered sub-section headers.
    """
    lines_metadata = []
    current_law = None
    current_section = "Intro"
    
    for page in pages:
        page_num = page["page_number"]
        raw_text = page["text"] or ""
        
        # Check if the page is a Law transition page
        stripped_text = raw_text.strip()
        # Law transition page text is usually like "Law\n1" or "Law\n12"
        law_match = re.match(r'^Law\s*\n\s*(\d+)$', stripped_text, re.IGNORECASE)
        if law_match:
            current_law = int(law_match.group(1))
            current_section = "Preamble"
            lines_metadata.append({
                "text": stripped_text.replace("\n", " "),
                "page_number": page_num,
                "law": f"Law {current_law}: {LAW_TITLES.get(current_law, '')}",
                "section": "Transition Page"
            })
            continue
            
        # Handle outside standard Law pages
        if edition == "2025/26" and page_num >= 146:
            current_law = "VAR Protocol"
            current_section = "Video Assistant Referee (VAR) Protocol"
        elif edition == "2024/25" and page_num < 36:
            current_law = "Introductory Material"
            if 1 <= page_num <= 5:
                current_section = "Preface"
            elif 6 <= page_num <= 8:
                current_section = "Contents"
            elif 9 <= page_num <= 15:
                current_section = "About the Laws"
            elif 16 <= page_num <= 19:
                current_section = "Notes and modifications"
            elif 20 <= page_num <= 23:
                current_section = "General modifications"
            elif 24 <= page_num <= 27:
                current_section = "Guidelines for temporary dismissals (sin bins)"
            elif 28 <= page_num <= 29:
                current_section = "Guidelines for return substitutes"
            else:
                current_section = "Additional permanent concussion substitutions protocol"
        elif edition == "2024/25" and page_num > 141:
            if 142 <= page_num <= 155:
                current_law = "VAR Protocol"
                current_section = "Video Assistant Referee (VAR) Protocol"
            elif 156 <= page_num <= 170:
                current_law = "Law Changes"
                current_section = "Law Changes 2024/25"
            elif 171 <= page_num <= 183:
                current_law = "Glossary"
                current_section = "Glossary of Football Terms"
            else:
                current_law = "Practical Guidelines"
                current_section = "Practical Guidelines for Match Officials"
                
        # Split text into lines
        lines = page.get("lines", [{"text": line} for line in raw_text.split("\n")])
        for line in lines:
            line_stripped = line["text"].strip()
            if not line_stripped:
                continue
                
            # If we are inside a Law, check for numbered section headers
            if isinstance(current_law, int):
                # E.g. "1. Field surface" or "12. Commercial advertising"
                section_match = re.match(r'^(\d+)\.\s+([A-Z].*)$', line_stripped)
                if section_match:
                    current_section = line_stripped
                    
            lines_metadata.append({
                **line,
                "text": line_stripped,
                "page_number": page_num,
                "law": f"Law {current_law}: {LAW_TITLES.get(current_law, '')}" if isinstance(current_law, int) else str(current_law),
                "section": current_section
            })
            
    return lines_metadata

def normalize_excerpt(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def make_chunk(spans, law, section, strategy, text=None):
    """Build citation metadata from the actual text contributing to this chunk."""
    page_spans = []
    for span in spans:
        page = span["page_number"]
        if page_spans and page_spans[-1]["page_number"] == page:
            page_spans[-1]["text"] += "\n" + span["text"]
        else:
            page_spans.append({"page_number": page, "text": span["text"]})
    source = json.dumps([law, section, page_spans], ensure_ascii=False, sort_keys=True)
    return {
        "id": "src-" + hashlib.sha256(source.encode()).hexdigest()[:20],
        "text": text if text is not None else "\n".join(span["text"] for span in spans),
        "law": law,
        "section": section,
        "spans": page_spans,
        "strategy": strategy,
    }


def chunk_fixed_size(pages: list[dict]) -> list[dict]:
    lines = parse_document_to_lines(pages)
    chunks = []
    window = []
    tokens = 0
    def fixed_chunk(window):
        body = [line for line, _ in window]
        laws = " / ".join(dict.fromkeys(line["law"] for line in body))
        sections = {line["section"] for line in body}
        section = next(iter(sections)) if len(sections) == 1 else "Multiple sections"
        return make_chunk(body, laws, section, "fixed")

    for line in lines:
        size = count_tokens(line["text"] + "\n")
        if window and tokens + size > CHUNK_SIZE:
            chunks.append(fixed_chunk(window))
            overlap = []
            tokens = 0
            for item, cost in reversed(window):
                if tokens + cost > min(CHUNK_OVERLAP, CHUNK_SIZE - size):
                    break
                overlap.append((item, cost))
                tokens += cost
            window = list(reversed(overlap))
        window.append((line, size))
        tokens += size
    if window:
        chunks.append(fixed_chunk(window))
    return chunks


def baseline_section(lines, law, section):
    """Keep the original sentence packing and project each slice back onto PDF lines."""
    text = "\n".join(line["text"] for line in lines)
    offsets = []
    offset = 0
    for line in lines:
        end = offset + len(line["text"])
        offsets.append((offset, end, line["page_number"]))
        offset = end + 1

    def chunk(start, end, body):
        spans = [
            {"page_number": page, "text": text[max(start, left):min(end, right)]}
            for left, right, page in offsets if left < end and start < right
        ]
        return make_chunk(spans, law, section, "semantic", text=body)

    if count_tokens(text) <= 250:
        yield chunk(0, len(text), text)
        return

    start = cursor = tokens = 0
    sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        left = text.index(sentence, cursor)
        size = count_tokens(sentence)
        if sentences and tokens + size > 250:
            yield chunk(start, cursor, " ".join(sentences))
            sentences = []
            tokens = 0
        if not sentences:
            start = left
        sentences.append(sentence)
        tokens += size
        cursor = left + len(sentence)
    if sentences:
        yield chunk(start, cursor, " ".join(sentences))


def chunk_by_structure(pages: list[dict], *, baseline=False, edition="2024/25") -> list[dict]:
    lines = parse_document_to_lines(pages, edition=edition)
    splitter = baseline_section if baseline else structured_section
    return [
        chunk
        for (law, section), group in groupby(lines, key=lambda line: (line["law"], line["section"]))
        for chunk in splitter(list(group), law, section)
    ]


def rule_blocks(lines):
    """Split at paragraphs and peer bullets while preserving wrapped source lines."""
    blocks = []
    block = []
    for line in lines:
        is_bullet = line["text"].startswith("•")
        page_break = block and block[-1]["page_number"] != line["page_number"]
        if block and (is_bullet or (line.get("paragraph") and not page_break) or
                      (page_break and block[-1]["text"].endswith((".", ":", ";")))):
            blocks.append(block)
            block = []
        block.append(line)
    if block:
        blocks.append(block)
    return blocks


def structured_section(lines, law, section):
    section_heading = lines[:1] if lines[0]["text"] == section else []
    body = lines[len(section_heading):]
    if not body:
        yield make_chunk(lines, law, section, "semantic")
        return

    def topic_groups():
        heading = []
        topic = []
        for line in body:
            if line.get("heading") and not line["text"].startswith("•"):
                if topic:
                    yield heading, topic
                    topic = []
                    heading = []
                heading.append(line)
            else:
                topic.append(line)
        if topic or heading:
            yield heading, topic

    for heading, topic in topic_groups():
        prefix = section_heading + heading
        current = []
        # Remember governing lead-ins when a list is split across chunks.
        lead = []
        nested_lead = []
        parent_indent = None
        for block in rule_blocks(topic):
            first, last = block[0], block[-1]
            bullet = first["text"].startswith("•")
            indent = first.get("indent")
            if not bullet:
                lead = block if last["text"].endswith(":") else []
                nested_lead = []
                parent_indent = None
                dependencies = []
            else:
                if indent is None or parent_indent is None or indent <= parent_indent + 1:
                    nested_lead = []
                    parent_indent = indent
                dependencies = lead + nested_lead
                if last["text"].endswith(":"):
                    nested_lead = block
            addition = [line for line in dependencies if line not in current] + block
            combined = prefix + current + addition
            if current and count_tokens("\n".join(line["text"] for line in combined)) > 250:
                yield make_chunk(prefix + current, law, section, "semantic")
                current = dependencies + block
            else:
                current.extend(addition)
        if current or prefix:
            yield make_chunk(prefix + current, law, section, "semantic")
