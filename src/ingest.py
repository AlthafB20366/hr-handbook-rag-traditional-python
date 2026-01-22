import fitz
import re
from pathlib import Path

PDF_PATH = Path(__file__).parent.parent / "data" / "hr_handbook.pdf"


def extract_text(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    pages = [page.get_text() for page in doc]
    return "\n".join(pages)


def clean_text(text: str) -> str:
    # Normalize whitespace
    text = re.sub(r'\n{2,}', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def split_into_sections(text: str):
    """
    Split document into numbered sections.
    Returns list of (section_title, section_body)
    """
    pattern = r'(?=\n\d+\.\s)'
    raw_sections = re.split(pattern, text)

    sections = []
    for sec in raw_sections:
        sec = sec.strip()
        if not sec:
            continue

        lines = sec.split('\n', 1)
        title = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""

        sections.append((title, body))

    return sections


def hierarchical_chunking(sections):
    """
    Section → Paragraph-level chunks
    """
    chunks = []

    for title, body in sections:
        paragraphs = [p.strip() for p in body.split('\n') if len(p.strip()) > 40]

        for para in paragraphs:
            chunk = {
                "section": title,
                "content": para
            }
            chunks.append(chunk)

    return chunks

def section_based_chunking(sections):
    """
    One chunk per HR section
    """
    chunks = []

    for title, body in sections:
        content = f"{title}\n{body}".strip()

        if len(content) > 100:
            chunks.append({
                "section": title,
                "content": content
            })

    return chunks


if __name__ == "__main__":
    raw_text = extract_text(PDF_PATH)
    cleaned_text = clean_text(raw_text)

    sections = split_into_sections(cleaned_text)
   
    chunks = section_based_chunking(sections)


    print(f"\n✅ Total hierarchical chunks created: {len(chunks)}\n")

    for i, chunk in enumerate(chunks, start=1):
        print(f"--- Chunk {i} ---")
        print(f"Section: {chunk['section']}")
        print(f"Content: {chunk['content']}")
        print()
