# Wave 4 document intelligence results - 2026-12-14

## Multi-column PDF reading order

Probe: a committed two-column fixture with left and right column lines sharing
baselines.

Observation: `pdfplumber.Page.extract_text_lines()` **merges same-baseline words
across columns** into one line, e.g.:

```
'Left column first sentence. Right column first sentence.'  x0=72  x1=441
```

Line-level column detection therefore cannot work: the columns never appear as
separate lines.

Fix:

1. Rebuild lines from `extract_words()`, grouping words by baseline and splitting a
   group whenever the horizontal gap exceeds `max(20pt, 4% of page width)`.
2. Order each page column-wise: lines from the left column first, full-width lines
   (titles/captions) flush both columns and keep their vertical position.

Evidence: the committed `two_column.pdf.b64` fixture now reads the entire left column
before the right; the single-column `sample_paper` golden test is unchanged.

## Formats

`DocumentFormat` already lists only formats with real parsers (PDF, Markdown, text).
HTML/DOCX remain out until implemented.

## Tests

4 new tests (word-gap line splitting is exercised through the fixture; column
ordering, full-width flush, single-column stability, two-column golden reading order).
279 total.
