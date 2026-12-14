"""Command line interface.

  python -m app.cli ingest [--reset] [--pdf-dir DIR]
  python -m app.cli search "question" [--top-k 5] [--mode hybrid|semantic]
  python -m app.cli docs
"""

import argparse
import json
import logging
import os
import sys


def main():
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="PDF semantic search")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="index new/changed PDFs from the PDF folder")
    p_ingest.add_argument("--reset", action="store_true", help="drop the tables and re-embed everything")
    p_ingest.add_argument("--pdf-dir", help="override PDF_DIR")

    p_search = sub.add_parser("search", help="search the indexed PDFs")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--mode", choices=["hybrid", "semantic"], default="hybrid")
    p_search.add_argument("--json", action="store_true", help="print raw JSON")

    sub.add_parser("docs", help="list indexed documents")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if getattr(args, "pdf_dir", None):
        os.environ["PDF_DIR"] = os.path.abspath(args.pdf_dir)

    from .service import KnowledgeBase

    kb = KnowledgeBase(reset=getattr(args, "reset", False))
    try:
        if args.command == "ingest":
            summary = kb.ingest()
            print(json.dumps(summary, indent=2))
            return 1 if summary["failed"] else 0

        if args.command == "docs":
            for d in kb.list_documents():
                print(f"{d['source']:<55} {d['pages']:>4} pages {d['chunks']:>5} chunks  {d['embedding_model']}")
            return 0

        results = kb.search(args.query, args.top_k, args.mode)
        if args.json:
            print(json.dumps(results, indent=2))
            return 0
        if not results:
            print("No results.")
        for i, r in enumerate(results, 1):
            pages = f"p.{r['page_start']}" if r["page_start"] == r["page_end"] else f"pp.{r['page_start']}-{r['page_end']}"
            print(f"\n#{i}  {r['source']} {pages}  similarity={r['similarity']:.3f}  score={r['score']:.4f}")
            print(r["content"])
        return 0
    finally:
        kb.close()


if __name__ == "__main__":
    sys.exit(main())
