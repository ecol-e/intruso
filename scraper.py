import httpx
from bs4 import BeautifulSoup

TIMEOUT = 15
THIN_PAGE_THRESHOLD = 150   # words — below this we try Playwright
TRUNCATE_CHARS = 25_000     # max chars sent to LLM

_STRIP_TAGS = ["script", "style", "nav", "header", "footer", "aside", "noscript"]


def _extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())


def _fetch_with_httpx(url: str) -> tuple[str, str]:
    """Returns (text, 'httpx') or raises."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; Intruso/1.0; +https://intruso.app)"
        )
    }
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return _extract_text(resp.text), "httpx"


def _fetch_with_playwright(url: str) -> tuple[str, str]:
    """Returns (text, 'playwright') or raises. Optional dep."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(url, timeout=TIMEOUT * 1000, wait_until="networkidle")
            html = page.content()
            return _extract_text(html), "playwright"
        finally:
            browser.close()


def fetch_page(url: str) -> tuple[str, str]:
    """
    Fetch and extract plain text from a URL.

    Returns (text, method) where method is 'httpx', 'playwright', or 'unreachable'.
    text is empty string when unreachable.
    """
    if not url or not isinstance(url, str) or not url.startswith(("http://", "https://")):
        url = f"https://{url.lstrip('/')}" if url else ""

    if not url:
        return "", "unreachable"

    try:
        text, method = _fetch_with_httpx(url)
    except Exception:
        try:
            text, method = _fetch_with_playwright(url)
        except ImportError:
            return "", "unreachable"
        except Exception:
            return "", "unreachable"
    else:
        if len(text.split()) < THIN_PAGE_THRESHOLD:
            try:
                playwright_text, playwright_method = _fetch_with_playwright(url)
                if len(playwright_text.split()) > len(text.split()):
                    text, method = playwright_text, playwright_method
            except (ImportError, Exception):
                pass  # keep httpx result

    return text[:TRUNCATE_CHARS], method
