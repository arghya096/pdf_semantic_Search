
import arxiv
import csv
from pathlib import Path
from urllib.request import urlretrieve

OUTPUT_DIR = Path("loadtest_pdfs")
OUTPUT_DIR.mkdir(exist_ok=True)

NUMBER_OF_PDFS = 50

search = arxiv.Search(
    query="cat:cs.SE OR cat:cs.IR OR cat:cs.DS",
    max_results=NUMBER_OF_PDFS,
    sort_by=arxiv.SortCriterion.SubmittedDate,
    sort_order=arxiv.SortOrder.Descending
)

client = arxiv.Client(
    page_size=50,
    delay_seconds=3,
    num_retries=3
)

metadata = []
successful = 0
failed = 0

for i, paper in enumerate(client.results(search), start=1):
    paper_id = paper.get_short_id().replace("/", "_")
    filename = f"{i:03d}_{paper_id}.pdf"
    filepath = OUTPUT_DIR / filename

    try:
        # Preserve PDFs already downloaded during the previous run.
        if filepath.exists() and filepath.stat().st_size > 0:
            print(f"Already downloaded {i}/{NUMBER_OF_PDFS}: {filename}")
        else:
            print(f"Downloading {i}/{NUMBER_OF_PDFS}: {paper.title}")

            urlretrieve(paper.pdf_url, str(filepath))

            # Basic validation that the downloaded file is a PDF.
            with open(filepath, "rb") as f:
                if f.read(5) != b"%PDF-":
                    filepath.unlink(missing_ok=True)
                    raise ValueError("Downloaded file is not a valid PDF")

        size_mb = filepath.stat().st_size / (1024 * 1024)

        metadata.append({
            "filename": filename,
            "title": paper.title,
            "published": str(paper.published),
            "size_mb": round(size_mb, 2),
            "source": paper.entry_id
        })

        successful += 1

    except Exception as exc:
        print(f"Failed: {paper_id}: {exc}")
        failed += 1

if metadata:
    with open(OUTPUT_DIR / "metadata.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metadata[0].keys())
        writer.writeheader()
        writer.writerows(metadata)

print("\n========== DOWNLOAD SUMMARY ==========")
print(f"Successful: {successful}")
print(f"Failed: {failed}")
print(f"PDF files present: {len(list(OUTPUT_DIR.glob('*.pdf')))}")
print(f"Folder size: {sum(p.stat().st_size for p in OUTPUT_DIR.glob('*.pdf')) / (1024*1024):.2f} MB")
