"""Command line interface.

  python -m app.cli ingest [--reset] [--pdf-dir DIR]
  python -m app.cli search "question" [--top-k 5] [--mode hybrid|semantic] [--version latest|all|N] [--source S]
  python -m app.cli ask "question" [--top-k 6] [--version latest|all|N] [--source S]
  python -m app.cli docs
  python -m app.cli add-version NEW.pdf --of EXISTING.pdf
  python -m app.cli compare EXISTING.pdf [--from 1] [--to 2] [--other OTHER.pdf] [--question "..."]
  python -m app.cli agent "question"     (needs the MCP server: python -m app.mcp_server --transport streamable-http)
"""

import argparse
import json
import logging
import os
import sys


def _version(value):
    return value if value in ("latest", "all") else int(value)


def _pages(pages):
    if not pages:
        return "-"
    return f"p.{pages[0]}" if pages[0] == pages[1] else f"pp.{pages[0]}-{pages[1]}"


def main():
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="PDF semantic search")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="index new/changed PDFs (a changed PDF becomes a new version)")
    p_ingest.add_argument("--reset", action="store_true", help="drop the tables and re-embed everything")
    p_ingest.add_argument("--pdf-dir", help="override PDF_DIR")

    p_search = sub.add_parser("search", help="search the indexed PDFs")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--mode", choices=["hybrid", "semantic"], default="hybrid")
    p_search.add_argument("--version", type=_version, default="latest", help="latest (default), all, or a number")
    p_search.add_argument("--source", help="restrict to one document")
    p_search.add_argument("--json", action="store_true", help="print raw JSON")

    p_ask = sub.add_parser("ask", help="answer a question from the indexed PDFs with the LLM")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int)
    p_ask.add_argument("--mode", choices=["hybrid", "semantic"], default="hybrid")
    p_ask.add_argument("--version", type=_version, default="latest")
    p_ask.add_argument("--source")

    sub.add_parser("docs", help="list indexed documents and their versions")

    p_add = sub.add_parser("add-version", help="store a PDF as a new version of an existing document")
    p_add.add_argument("file")
    p_add.add_argument("--of", required=True, dest="target", help="existing document (source name)")

    p_cmp = sub.add_parser("compare", help="what changed between two versions")
    p_cmp.add_argument("source")
    p_cmp.add_argument("--from", type=int, dest="from_version")
    p_cmp.add_argument("--to", type=int, dest="to_version")
    p_cmp.add_argument("--other", help="compare with the latest version of another document")
    p_cmp.add_argument("--question", help="focus the explanation on this question")
    p_cmp.add_argument("--no-summary", action="store_true", help="diff only, no LLM call")
    p_cmp.add_argument("--json", action="store_true")

    p_agent = sub.add_parser("agent", help="research agent that plans its own searches via the MCP server")
    p_agent.add_argument("question")
    p_agent.add_argument("--json", action="store_true")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if getattr(args, "pdf_dir", None):
        os.environ["PDF_DIR"] = os.path.abspath(args.pdf_dir)

    if args.command == "agent":
        import asyncio

        from .agent import DocumentAgent
        from .config import get_settings

        agent = DocumentAgent(get_settings())
        if args.json:
            print(json.dumps(asyncio.run(agent.run(args.question)), indent=2, default=str))
            return 0

        async def follow():
            async for e in agent.run_stream(args.question):
                t = f"[{e['t_ms']:>8.0f} ms]"
                if e["type"] == "start":
                    print(f"{t} trace {e['trace_id']} | model {e['model']}")
                elif e["type"] == "tools":
                    print(f"{t} tools: {', '.join(e['available'])}")
                elif e["type"] == "llm":
                    print(f"{t} LLM step {e['step']} ({e['ms']:.0f} ms) -> {e['decision']}")
                elif e["type"] == "tool_call":
                    print(f"{t}   call {e['tool']}({json.dumps(e['args'])})")
                elif e["type"] == "tool_result":
                    print(f"{t}   result {e['tool']}: {e['chars']} chars in {e['ms']:.0f} ms")
                elif e["type"] == "answer":
                    print("\n" + e["text"] + "\n")
                elif e["type"] == "done":
                    print(f"{t} done | {e['llm_calls']} LLM calls | tokens {e['tokens']} | stopped={e['stopped']}")
                elif e["type"] == "error":
                    print(f"{t} ERROR {e['error']}")

        asyncio.run(follow())
        return 0

    from .service import KnowledgeBase

    kb = KnowledgeBase(reset=getattr(args, "reset", False))
    try:
        if args.command == "ingest":
            summary = kb.ingest()
            print(json.dumps(summary, indent=2))
            return 1 if summary["failed"] else 0

        if args.command == "docs":
            for d in kb.list_documents():
                print(f"{d['source']}  ({d['title']})")
                for v in d["versions"]:
                    marker = "*" if v["is_latest"] else " "
                    print(f"  {marker} v{v['version']:<3} {v['pages']:>4} pages {v['chunks']:>5} chunks  "
                          f"{v['ingested_at'][:19]}  {v['label'] or ''}  {v['embedding_model']}")
            return 0

        if args.command == "add-version":
            with open(args.file, "rb") as f:
                source = kb.save_upload(os.path.basename(args.file), f, as_version_of=args.target)
            print(json.dumps(kb.ingest(only={source}, prune=False), indent=2))
            return 0

        if args.command == "compare":
            from .rag import RagService

            result = RagService(kb).compare(
                args.source, args.from_version, args.to_version, args.other, args.question,
                summarize=not args.no_summary,
            )
            if args.json:
                print(json.dumps(result, indent=2, default=str))
                return 0
            f, t, s = result["from"], result["to"], result["stats"]
            print(f"{f['source']} v{f['version']}  ->  {t['source']} v{t['version']}")
            print(f"lines +{s['lines_added']} -{s['lines_removed']} in {s['change_blocks']} blocks | "
                  f"chunks unchanged {s['chunks_unchanged']}, added {s['chunks_added']}, removed {s['chunks_removed']}")
            if result["summary"]:
                print("\n" + result["summary"])
            print("\nChanges:")
            for i, c in enumerate(result["changes"][:30], 1):
                print(f"\n[c{i}] {c['type'].upper()}  old {_pages(c['old_pages'])} -> new {_pages(c['new_pages'])}")
                for line in c["old"].splitlines()[:6]:
                    print(f"  - {line}")
                for line in c["new"].splitlines()[:6]:
                    print(f"  + {line}")
            return 0

        if args.command == "ask":
            from .rag import RagService

            sources = []
            for event in RagService(kb).ask_stream(args.question, args.top_k, args.mode, args.version, args.source):
                if event["type"] == "token":
                    print(event["text"], end="", flush=True)
                elif event["type"] == "sources":
                    sources = event["sources"]
            print("\n\nSources:")
            for s in sources:
                print(f"  [{s['n']}] {s['source']} v{s['version']} p.{s['page_start']}-{s['page_end']}  "
                      f"similarity={s['similarity']:.3f}")
            return 0

        results = kb.search(args.query, args.top_k, args.mode, version=args.version, source=args.source)
        if args.json:
            print(json.dumps(results, indent=2))
            return 0
        if not results:
            print("No results.")
        for i, r in enumerate(results, 1):
            pages = f"p.{r['page_start']}" if r["page_start"] == r["page_end"] else f"pp.{r['page_start']}-{r['page_end']}"
            print(f"\n#{i}  {r['source']} v{r['version']} {pages}  similarity={r['similarity']:.3f}  score={r['score']:.4f}")
            print(r["content"])
        return 0
    finally:
        kb.close()


if __name__ == "__main__":
    sys.exit(main())
