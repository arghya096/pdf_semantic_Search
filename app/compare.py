"""Ask the same questions to two running instances and compare answers, sources and latency.

Uses only the Python standard library, so it can run on the host without installing anything.

  python -m app.compare "What problem does LoRA solve?"
  python -m app.compare --questions questions.txt --out comparison.md
  python -m app.compare "..." --a http://localhost:8000 --b http://localhost:8001
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def _check_url(url):
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise SystemExit(f"Only http(s) URLs are allowed: {url}")
    return url.rstrip("/")


def _request(url, api_key, payload=None, timeout=600):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ask(base, question, api_key, top_k):
    payload = {"question": question}
    if top_k:
        payload["top_k"] = top_k
    start = time.perf_counter()
    try:
        result = _request(f"{base}/api/ask", api_key, payload)
    except urllib.error.HTTPError as exc:
        result = {"answer": f"HTTP {exc.code}: {exc.read().decode(errors='replace')}", "sources": []}
    except urllib.error.URLError as exc:
        result = {"answer": f"Request failed: {exc.reason}", "sources": []}
    result["wall_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


def describe(base, api_key):
    try:
        health = _request(f"{base}/health", api_key)
        return f"LLM {health.get('llm_model')} · embeddings {health.get('embedding_model')}"
    except (urllib.error.URLError, ValueError) as exc:
        return f"unreachable ({exc})"


def render(question, results):
    lines = [f"## {question}", "", "| Instance | Models | Total ms | Retrieval ms | Generation ms | Top sources |", "|---|---|---|---|---|---|"]
    for name, base, models, r in results:
        t = r.get("timings_ms", {})
        top = ", ".join(f"{s['source']} p.{s['page_start']}" for s in r.get("sources", [])[:3]) or "-"
        lines.append(
            f"| {name} ({base}) | {models} | {r['wall_ms']} | {t.get('retrieval', '-')} | {t.get('generation', '-')} | {top} |"
        )
    for name, _, _, r in results:
        lines += ["", f"### {name}", "", r.get("answer", "").strip()]
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(prog="python -m app.compare", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="a single question")
    parser.add_argument("--questions", help="text file with one question per line")
    parser.add_argument("--a", default="http://localhost:8000", help="first instance (default: cloud models)")
    parser.add_argument("--b", default="http://localhost:8001", help="second instance (default: local models)")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--api-key", default=os.getenv("APP_API_KEY", ""))
    parser.add_argument("--out", help="write a Markdown report")
    args = parser.parse_args()

    questions = [args.question] if args.question else []
    if args.questions:
        with open(args.questions, encoding="utf-8") as f:
            questions += [line.strip() for line in f if line.strip() and not line.startswith("#")]
    if not questions:
        parser.error("give a question or --questions FILE")

    instances = [("A", _check_url(args.a)), ("B", _check_url(args.b))]
    models = {base: describe(base, args.api_key) for _, base in instances}
    report = []
    for question in questions:
        results = [(name, base, models[base], ask(base, question, args.api_key, args.top_k)) for name, base in instances]
        section = render(question, results)
        print(section)
        report.append(section)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("# Answer comparison\n\n" + "\n".join(report))
        print(f"Saved {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
