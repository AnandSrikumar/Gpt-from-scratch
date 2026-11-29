from dataclasses import dataclass
import json

import pymupdf4llm

import logging
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "pdf_extraction.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

log = logging.getLogger(__name__)


PDF_BLOCKS_INCLUDE = ['text', 'table', 'list-item', 'section-header', 'page-header']
PDF_TEXT_BLOCKS = ['text', 'section-header', 'list-item', 'page-header']

@dataclass
class PdfOrigin:
    x: float | None = None
    y: float | None = None


def _extract_text(textlines: list[dict], origin: PdfOrigin) -> str:
    text = ""
    for line in textlines:
        spans = line['spans']
        for span in spans:
            curr_origin = span['origin']
            curr_text = span['text']
            if origin.y is None:
                text += curr_text + " "
            elif abs(curr_origin[1] - origin.y) < 2.0:
                text += " " + curr_text
            else:
                text += "\n"+curr_text
            origin.x = curr_origin[0]
            origin.y = curr_origin[1] # Need x and y for origin, in future, we use x to detect code blocks
    return text + "\n"


def _extract_table(table: dict, origin: PdfOrigin) -> str:
    extract = table['extract']
    if len(extract) < 2:
        log.warning("Skipping table with fewer than 2 rows: %s", len(extract))
        return ""
    header = extract[0]
    text = ""
    for x in range(1, len(extract)):
        row = extract[x]
        if len(header) != len(row):
            log.warning("Skipping malformed table row at index %s with length %s (expected %s)", x, len(row), len(header))
            continue
        for y, item in enumerate(row):
            text += f"{header[y]}:\n{item}\n"
        text += "\n\n"
    table_origin = table['bbox']
    origin.x = table_origin[0]
    origin.y = table_origin[1]
    return text


def extract_pdf_code(path: str) -> dict:
    log.info("Starting PDF code extraction for: %s", path)
    text = ""
    try:
        pdf_json = json.loads(pymupdf4llm.to_json(path))
    except Exception:
        log.exception("Failed to parse PDF JSON for file: %s", path)
        raise

    if not pdf_json.get('pages'):
        log.warning("No pages detected in PDF: %s", path)
        raise ValueError(f"No pages detected in PDF: {path}")

    jsonl = {
        k: v for k, v in pdf_json.items()
        if k not in ("toc", "pages")
    }
    pages = pdf_json['pages']
    page_count = 0
    box_count = 0
    for page in pages:
        page_count += 1
        origin = PdfOrigin()
        try:
            boxes = page['boxes']
            for box in boxes:
                boxclass = box['boxclass']
                box_count += 1
                if boxclass not in PDF_BLOCKS_INCLUDE:
                    continue #ignore images, page headers, etc
                if boxclass in PDF_TEXT_BLOCKS:
                    text += _extract_text(box['textlines'], origin)
                    continue
                if boxclass == 'table':
                    text += _extract_table(box['table'], origin)
                    continue
        except Exception as e:
            log.error(f"failed {page} of {path}: {e}")

    log.info("Finished PDF code extraction for %s. Pages processed: %s, boxes checked: %s, extracted text length: %s",
             path, page_count, box_count, len(text))
    jsonl['text'] = text
    return jsonl


def extract_pdf_prose(path: str) -> dict:
    log.info("Starting PDF prose extraction for: %s", path)
    try:
        text = pymupdf4llm.to_text(path)
    except Exception:
        log.exception("Failed to extract prose from PDF: %s", path)
        raise
    name = Path(path).name
    result = {"text": text, 'filename': name}
    log.info("Finished PDF prose extraction for %s. Extracted text length: %s", path, len(text))
    return result
    