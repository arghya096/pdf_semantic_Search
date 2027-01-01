import pytest

pytest.importorskip("httpx")

from app.browsing import BlockedURLError, check_url  # noqa: E402


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://localhost:5432/",
        "http://10.0.0.5/",
        "http://192.168.1.10/",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata endpoint
        "http://[::1]/",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http:///no-host",
    ],
)
def test_blocks_non_public_or_non_http_urls(url):
    with pytest.raises(BlockedURLError):
        check_url(url)


def test_allow_list_rejects_other_domains_before_resolving():
    with pytest.raises(BlockedURLError, match="WEB_ALLOWED_DOMAINS"):
        check_url("https://example.com/", allowed_domains=("arxiv.org",))


def test_public_ip_literal_is_allowed():
    check_url("https://8.8.8.8/")


def test_allow_list_matches_subdomains_only():
    from app.browsing import _host_allowed

    assert _host_allowed("export.arxiv.org", ("arxiv.org",))
    assert not _host_allowed("evilarxiv.org", ("arxiv.org",))
