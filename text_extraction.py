
import argparse
import json
import logging
import os
import time

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from gpt.pdf_file_extractor import extract_pdf_code, extract_pdf_prose


log = logging.getLogger(__name__)


def configure_logging():
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)-8s | "
            "%(processName)s | %(message)s"
        ),
        handlers=[
            logging.FileHandler(
                log_dir / "batch_extraction.log",
                encoding="utf-8",
            ),
            logging.StreamHandler(),
        ],
    )


def discover_pdfs(directories, mode):
    """Return (path, mode) pairs from the supplied directories."""
    tasks = []

    for directory in directories:
        folder = Path(directory)

        if not folder.is_dir():
            log.warning("Directory does not exist: %s", folder)
            continue

        # Only PDFs directly inside each folder.
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() == ".pdf":
                tasks.append((str(path), mode))

    return tasks


def extract_worker(path, mode):
    """Runs inside a worker process."""
    if mode == "prose":
        result = extract_pdf_prose(path)
    elif mode == "code":
        result = extract_pdf_code(path)
    else:
        raise ValueError(f"Unknown extraction mode: {mode}")

    if not result.get("text", "").strip():
        raise ValueError("Extracted text is empty")

    return {
        "filename": Path(path).name,
        "source_path": path,
        "mode": mode,
        "text": result["text"],
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Parallel PDF extraction to JSONL"
    )

    parser.add_argument(
        "--prose",
        "--pros",
        nargs="+",
        default=[],
        metavar="DIR",
        help="Directories containing prose PDFs",
    )

    parser.add_argument(
        "--code",
        nargs="+",
        default=[],
        metavar="DIR",
        help="Directories containing technical/code PDFs",
    )

    parser.add_argument(
        "--save-path",
        required=True,
        type=Path,
        help="Output JSONL file",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of worker processes (default: up to 4)",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    configure_logging()

    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    tasks = (
        discover_pdfs(args.prose, "prose")
        + discover_pdfs(args.code, "code")
    )

    # Avoid accidentally processing the same PDF twice.
    unique_tasks = {}
    for path, mode in tasks:
        resolved = str(Path(path).resolve())

        if resolved in unique_tasks:
            previous_mode = unique_tasks[resolved][1]
            log.warning(
                "Duplicate PDF skipped: %s "
                "(existing mode=%s, new mode=%s)",
                path,
                previous_mode,
                mode,
            )
            continue

        unique_tasks[resolved] = (path, mode)

    tasks = list(unique_tasks.values())
    total = len(tasks)

    if not total:
        log.warning("No PDF files found. Nothing to process.")
        return

    args.save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log.info(
        "Starting batch | PDFs=%d | workers=%d | output=%s",
        total,
        args.workers,
        args.save_path,
    )

    start = time.perf_counter()
    success = 0
    failed = 0

    # Parent process owns the output file.
    with open(args.save_path, "w", encoding="utf-8") as output:
        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:

            futures = {
                executor.submit(extract_worker, path, mode): (path, mode)
                for path, mode in tasks
            }

            for future in as_completed(futures):
                path, mode = futures[future]

                try:
                    result = future.result()

                    output.write(
                        json.dumps(
                            result,
                            ensure_ascii=False,
                        ) + "\n"
                    )
                    output.flush()

                    success += 1
                    status = "SUCCESS"

                except Exception:
                    failed += 1
                    status = "FAILED"

                    log.exception(
                        "Extraction failed | file=%s | mode=%s",
                        path,
                        mode,
                    )

                completed = success + failed
                elapsed = time.perf_counter() - start
                rate = completed / elapsed if elapsed else 0
                remaining = total - completed
                eta = remaining / rate if rate else 0

                log.info(
                    "[%d/%d] %.1f%% | %s | %s | "
                    "success=%d failed=%d | ETA=%.1f min",
                    completed,
                    total,
                    completed / total * 100,
                    status,
                    Path(path).name,
                    success,
                    failed,
                    eta / 60,
                )

    duration = time.perf_counter() - start

    log.info(
        "BATCH COMPLETE | total=%d | success=%d | "
        "failed=%d | duration=%.1f min | output=%s",
        total,
        success,
        failed,
        duration / 60,
        args.save_path,
    )


if __name__ == "__main__":
    main()
