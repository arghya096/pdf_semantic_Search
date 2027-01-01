"""Web browsing for the agent: search the web and fetch pages or PDFs as plain text.

Fetching is guarded against SSRF: only http(s), only public IP addresses (checked for every redirect
hop), optional domain allow-list, size and time limits.
"""

import io
import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx

MAX_FETCH_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 8000
MAX_REDIRECTS = 5
TIMEOUT_S = 15
USER_AGENT = "pdf-semantic-search-agent/1.0 (+research assistant)"


class BlockedURLError(ValueError):
    pass


def _host_allowed(host, allowed_domains):
    if not allowed_domains:
        return True
    return any(host == d or host.endswith("." + d) for d in allowed_domains)


def check_url(url, allowed_domains=()):
    """Raise BlockedURLError unless the URL is http(s) and resolves only to public addresses."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise BlockedURLError("Only http(s) URLs with a host name are allowed")
    host = parsed.hostname.lower()
    if not _host_allowed(host, allowed_domains):
        raise BlockedURLError(f"{host} is not in WEB_ALLOWED_DOMAINS")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise BlockedURLError(f"Cannot resolve {host}") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        # Blocks loopback, private, link-local (incl. cloud metadata 169.254.169.254) and reserved ranges.
        if not address.is_global or address.is_multicast:
            raise BlockedURLError(f"{host} resolves to a non-public address")


def _extract_pdf(data):
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _extract_html(html, url):
    import trafilatura

    text = trafilatura.extract(html, url=url, include_comments=False, include_tables=True)
    if text:
        return text
    # Fallback for pages trafilatura cannot parse: strip tags crudely.
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def fetch_url(url, allowed_domains=(), max_chars=MAX_TEXT_CHARS):
    """Fetch a web page or PDF and return its readable text (truncated to max_chars)."""
    current = url
    with httpx.Client(timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT}, follow_redirects=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            check_url(current, allowed_domains)
            with client.stream("GET", current) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Redirect without a Location header")
                    current = urljoin(current, location)
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                data = bytearray()
                for block in response.iter_bytes():
                    data.extend(block)
                    if len(data) > MAX_FETCH_BYTES:
                        raise ValueError(f"Response larger than {MAX_FETCH_BYTES // (1024 * 1024)} MB")
                break
        else:
            raise ValueError(f"More than {MAX_REDIRECTS} redirects")

    if content_type == "application/pdf" or bytes(data[:5]) == b"%PDF-":
        text = _extract_pdf(bytes(data))
    elif content_type.startswith("text/") or "html" in content_type or "xml" in content_type:
        text = _extract_html(data.decode(response.encoding or "utf-8", errors="replace"), current)
    else:
        raise ValueError(f"Unsupported content type: {content_type or 'unknown'}")

    text = text.strip()
    return {
        "url": url,
        "final_url": current,
        "content_type": content_type,
        "text": text[:max_chars],
        "truncated": len(text) > max_chars,
        "chars": len(text),
    }


def web_search(query, max_results=5, allowed_domains=()):
    """Search the web (DuckDuckGo, no API key) and return titles, URLs and snippets."""
    from ddgs import DDGS

    results = []
    for item in DDGS().text(query, max_results=max_results * 2):
        url = item.get("href") or item.get("url") or ""
        host = (urlparse(url).hostname or "").lower()
        if not url or not _host_allowed(host, allowed_domains):
            continue
        results.append({"title": item.get("title", ""), "url": url, "snippet": item.get("body", "")})
        if len(results) >= max_results:
            break
    return results
