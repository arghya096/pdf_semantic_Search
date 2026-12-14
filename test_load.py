
import csv
import json
import os
import time
import argparse
from pathlib import Path
from datetime import datetime

import requests


API_URL = "http://localhost:8000/api/documents"
API_KEY = os.getenv("APP_API_KEY")

parser = argparse.ArgumentParser()
parser.add_argument("--folder", default="loadtest_pdfs")
parser.add_argument("--pause", type=float, default=1.0)
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()

PDF_DIR = Path(args.folder)
OUTPUT = f"ingestion_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

headers = {}
if API_KEY:
    headers["X-API-Key"] = API_KEY

pdf_files = sorted(PDF_DIR.glob("*.pdf"))

if args.limit:
    pdf_files = pdf_files[:args.limit]

if not pdf_files:
    raise SystemExit(f"No PDFs found in {PDF_DIR.resolve()}")

print(f"Found {len(pdf_files)} PDFs")
print(f"Results will be saved to {OUTPUT}")

fields = [
    "filename",
    "file_size_mb",
    "start_timestamp",
    "end_timestamp",
    "duration_seconds",
    "http_status",
    "ingestion_status",
    "chunks_total_after",
    "response"
]

with open(OUTPUT, "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fields)
    writer.writeheader()

    for index, pdf in enumerate(pdf_files, start=1):
        print(f"\n[{index}/{len(pdf_files)}] Processing {pdf.name}")

        start_timestamp = datetime.now().astimezone().isoformat()
        start_time = time.perf_counter()

        http_status = ""
        ingestion_status = "FAILED"
        chunks_total = ""
        response_text = ""

        try:
            with pdf.open("rb") as file:
                response = requests.post(
                    API_URL,
                    headers=headers,
                    files=[
                        ("files", (pdf.name, file, "application/pdf"))
                    ],
                    timeout=1800
                )

            http_status = response.status_code
            response_text = response.text

            response.raise_for_status()

            result = response.json()
            ingest = result.get("ingest") or {}

            if result.get("saved") and not result.get("rejected"):
                if not ingest.get("failed") and not ingest.get("skipped"):
                    ingestion_status = "SUCCESS"
                else:
                    ingestion_status = "PARTIAL_OR_SKIPPED"

            chunks_total = ingest.get("total_chunks", "")

        except Exception as exc:
            response_text = str(exc)

        end_time = time.perf_counter()
        end_timestamp = datetime.now().astimezone().isoformat()
        duration = round(end_time - start_time, 3)

        row = {
            "filename": pdf.name,
            "file_size_mb": round(pdf.stat().st_size / (1024 * 1024), 3),
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
            "duration_seconds": duration,
            "http_status": http_status,
            "ingestion_status": ingestion_status,
            "chunks_total_after": chunks_total,
            "response": response_text
        }

        writer.writerow(row)
        csvfile.flush()

        print(
            f"Status: {ingestion_status} | "
            f"HTTP: {http_status} | "
            f"Duration: {duration}s | "
            f"Total chunks: {chunks_total}"
        )

        time.sleep(args.pause)

print("\nExperiment completed.")
print(f"CSV saved to {OUTPUT}")
