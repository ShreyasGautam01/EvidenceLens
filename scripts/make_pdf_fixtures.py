"""Generate the committed PDF test fixtures.

Fixtures are stored base64-encoded so the repository stays text-only while
still testing the real pdfplumber extraction path. Regenerate with:

    uv run python scripts/make_pdf_fixtures.py
"""

from __future__ import annotations

import base64
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "pdf"

Line = tuple[str, float, float, float]  # text, x, y, font size


def build_pdf(pages: list[list[Line]], title: str) -> bytes:
    """Build a minimal valid PDF with Helvetica text and title metadata."""
    objects: list[bytes] = []
    page_count = len(pages)
    font_index = 3 + page_count * 2
    info_index = font_index + 1
    kids = " ".join(f"{3 + index * 2} 0 R" for index in range(page_count))

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode())
    for index, lines in enumerate(pages):
        page_index = 3 + index * 2
        content_index = page_index + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
                f" /Contents {content_index} 0 R"
                f" /Resources << /Font << /F1 {font_index} 0 R >> >> >>"
            ).encode()
        )
        stream: list[str] = []
        for text, x, y, size in lines:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream.append(f"BT /F1 {size} Tf {x} {y} Td ({escaped}) Tj ET")
        content = ("\n".join(stream) + "\n").encode("latin-1")
        objects.append(
            b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"endstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(f"<< /Title ({title}) >>".encode())

    data = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n".encode()
    data += b"0000000000 65535 f \n"
    for offset in offsets:
        data += f"{offset:010d} 00000 n \n".encode()
    data += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {info_index} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(data)


def sample_paper() -> bytes:
    pages: list[list[Line]] = []
    for page in range(1, 4):
        lines: list[Line] = [
            ("EvidenceLens Journal 2026", 72, 750, 8),
            (f"Page {page}", 540, 750, 8),
        ]
        if page == 1:
            lines += [
                ("A Study of Retrieval", 72, 700, 18),
                ("Abstract", 72, 670, 13),
                ("This paper studies hybrid retrieval and its", 72, 650, 10),
                ("effect on evidence grounding quality.", 72, 636, 10),
            ]
        elif page == 2:
            lines += [
                ("2 Method", 72, 700, 13),
                ("We combine lexical and dense signals with", 72, 680, 10),
                ("reciprocal rank fusion and then rerank the", 72, 666, 10),
                ("candidates with a cross encoder.", 72, 652, 10),
            ]
        else:
            lines += [
                ("3 Results", 72, 700, 13),
                ("Hybrid retrieval outperformed both single", 72, 680, 10),
                ("retrie-", 72, 666, 10),
                ("val improved on every measured metric.", 72, 652, 10),
            ]
        pages.append(lines)
    return build_pdf(pages, "A Study of Retrieval")


def two_column_paper() -> bytes:
    lines: list[Line] = [
        ("A Two-Column Paper", 72, 740, 16),
        ("Left column first sentence.", 72, 700, 9),
        ("Right column first sentence.", 330, 700, 9),
        ("Left column second sentence.", 72, 686, 9),
        ("Right column second sentence.", 330, 686, 9),
        ("Left column third sentence.", 72, 672, 9),
        ("Right column third sentence.", 330, 672, 9),
    ]
    return build_pdf([lines], "A Two-Column Paper")


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, builder in (("sample_paper", sample_paper), ("two_column", two_column_paper)):
        encoded = base64.b64encode(builder()).decode("ascii")
        target = FIXTURES / f"{name}.pdf.b64"
        target.write_text(encoded + "\n", encoding="ascii")
        print(f"wrote {target} ({len(encoded)} base64 chars)")


if __name__ == "__main__":
    main()
