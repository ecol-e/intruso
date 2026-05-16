import httpx
from bs4 import BeautifulSoup

TIMEOUT = 15
THIN_PAGE_THRESHOLD = 150   # words — below this we try Playwright
MIN_USEFUL_WORDS = 30       # words — below this after both tiers → treat as unreachable
TRUNCATE_CHARS = 25_000     # max chars sent to LLM

_STRIP_TAGS = ["script", "style", "nav", "header", "footer", "aside", "noscript"]


def _extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())


def _classify_httpx_error(exc: Exception) -> str:
    msg = str(exc)
    if isinstance(exc, httpx.TimeoutException):
        return "unreachable:timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"unreachable:http-{exc.response.status_code}"
    if isinstance(exc, httpx.ConnectError):
        return "unreachable:dns" if "Name or service not known" in msg or "getaddrinfo" in msg.lower() else "unreachable:connection"
    if isinstance(exc, httpx.TooManyRedirects):
        return "unreachable:redirects"
    if "ssl" in msg.lower() or "certificate" in msg.lower():
        return "unreachable:ssl"
    return f"unreachable:unknown ({type(exc).__name__})"


_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "DNT": "1",
    "Upgrade-Insecure-Requests": "1",
}


def _fetch_with_httpx(url: str) -> tuple[str, str]:
    """Returns (text, 'httpx') or raises."""
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=_BROWSER_HEADERS) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return _extract_text(resp.text), "httpx"


def _fetch_with_playwright(url: str) -> tuple[str, str]:
    """Returns (text, 'playwright') or raises. Optional dep."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            ctx = browser.new_context(
                user_agent=_BROWSER_HEADERS["User-Agent"],
                extra_http_headers={
                    k: v for k, v in _BROWSER_HEADERS.items() if k != "User-Agent"
                },
            )
            page = ctx.new_page()
            page.goto(url, timeout=TIMEOUT * 1000, wait_until="networkidle")
            html = page.content()
            return _extract_text(html), "playwright"
        finally:
            browser.close()


def fetch_page(url: str) -> tuple[str, str]:
    """
    Fetch and extract plain text from a URL.

    Returns (text, method) where method is 'httpx', 'playwright', or
    'unreachable:<reason>' when the page could not be fetched.
    """
    if not url or not isinstance(url, str) or not url.startswith(("http://", "https://")):
        url = f"https://{url.lstrip('/')}" if url else ""

    if not url:
        return "", "unreachable:invalid-url"

    httpx_error: Exception | None = None
    try:
        text, method = _fetch_with_httpx(url)
    except Exception as exc:
        httpx_error = exc
        try:
            text, method = _fetch_with_playwright(url)
        except ImportError:
            return "", _classify_httpx_error(exc)
        except Exception:
            return "", _classify_httpx_error(exc)
    else:
        if len(text.split()) < THIN_PAGE_THRESHOLD:
            try:
                playwright_text, playwright_method = _fetch_with_playwright(url)
                if len(playwright_text.split()) > len(text.split()):
                    text, method = playwright_text, playwright_method
            except (ImportError, Exception):
                pass  # keep httpx result

    # Both tiers succeeded but returned too little content — JS challenge or WAF block
    if len(text.split()) < MIN_USEFUL_WORDS:
        return "", "unreachable:waf-challenge"

    return text[:TRUNCATE_CHARS], method
