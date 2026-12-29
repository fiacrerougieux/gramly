#!/usr/bin/env python3
"""Offline Playwright E2E regression check for every public page in docs/.

Serves docs/ in-process via Playwright route interception (no local TCP socket or
internet access needed) and verifies:
  - zero console errors, uncaught page errors, or broken local assets
  - required metadata (<title>, <meta name="description">, <link rel="canonical">, one <h1>)
  - zero horizontal overflow on desktop (1440x900) and mobile (390x844)
  - zero nameless visible links (<a href> without text, aria-label, or img alt)
  - zero visible SVG <text> labels clipped outside their SVG viewport
  - dark-mode contrast guard on disclosure-index.html initial badges
  - mobile navigation menu toggle and in-page section links

Usage:
    python3 scripts/e2e_site_check.py
"""
from __future__ import annotations

import mimetypes
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
ORIGIN = "http://gramly.local"

EXTRA_MIME = {
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".txt": "text/plain; charset=utf-8",
    ".webp": "image/webp",
}


def _discover_pages() -> list[str]:
    pages = []
    for path in sorted(DOCS.rglob("*.html")):
        text = path.read_text(encoding="utf-8")
        if 'http-equiv="refresh"' in text:
            continue
        pages.append(path.relative_to(DOCS).as_posix())
    return pages


def _attach_offline_router(context, broken_local: list[str]) -> None:
    def handle(route):
        url = route.request.url
        parsed = urlparse(url)
        if parsed.scheme in ("data", "blob"):
            route.continue_()
            return
        if parsed.netloc != "gramly.local":
            route.abort("blockedbyclient")
            return
        rel = parsed.path.lstrip("/") or "index.html"
        target = (DOCS / rel).resolve()
        if not str(target).startswith(str(DOCS.resolve())) or not target.is_file():
            broken_local.append(rel)
            route.fulfill(status=404, body="Not found", content_type="text/plain")
            return
        mime = EXTRA_MIME.get(target.suffix.lower()) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        route.fulfill(status=200, body=target.read_bytes(), content_type=mime)

    context.route("**/*", handle)


AUDIT_JS = """() => {
  const issues = [];
  const title = (document.title || '').trim();
  if (!title) issues.push('missing <title>');
  const desc = document.querySelector('meta[name="description"]')?.getAttribute('content')?.trim();
  if (!desc) issues.push('missing <meta name="description">');
  const canon = document.querySelector('link[rel="canonical"]')?.getAttribute('href')?.trim();
  if (!canon) issues.push('missing <link rel="canonical">');
  const h1s = [...document.querySelectorAll('h1')].filter(el => el.offsetParent !== null);
  if (h1s.length !== 1) issues.push(`expected 1 visible <h1>, found ${h1s.length}`);

  const overflow = document.documentElement.scrollWidth - document.documentElement.clientWidth;
  if (overflow > 1) issues.push(`horizontal overflow ${overflow}px`);

  let nameless = 0;
  for (const a of document.querySelectorAll('a[href]')) {
    const r = a.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    const style = getComputedStyle(a);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    const label = (a.getAttribute('aria-label') || a.textContent || '').trim();
    const imgAlt = a.querySelector('img[alt]:not([alt=""])');
    if (!label && !imgAlt) nameless++;
  }
  if (nameless > 0) issues.push(`${nameless} visible link(s) without accessible name`);

  let clippedSvg = 0;
  for (const svg of document.querySelectorAll('svg')) {
    const sr = svg.getBoundingClientRect();
    if (sr.width < 10 || sr.height < 10) continue;
    for (const t of svg.querySelectorAll('text')) {
      const style = getComputedStyle(t);
      if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) < 0.05) continue;
      if (!(t.textContent || '').trim()) continue;
      const tr = t.getBoundingClientRect();
      if (tr.width === 0 || tr.height === 0) continue;
      if (tr.left < sr.left - 3 || tr.right > sr.right + 3 || tr.top < sr.top - 3 || tr.bottom > sr.bottom + 3) {
        clippedSvg++;
      }
    }
  }
  if (clippedSvg > 0) issues.push(`${clippedSvg} clipped SVG <text> element(s)`);
  return issues;
}"""


def run_checks() -> list[str]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return ["playwright is not installed (run: pip install playwright && playwright install chromium)"]

    pages = _discover_pages()
    failures: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            for label, viewport, scheme in (
                ("desktop-light", {"width": 1440, "height": 900}, "light"),
                ("desktop-dark", {"width": 1440, "height": 900}, "dark"),
                ("mobile-light", {"width": 390, "height": 844}, "light"),
            ):
                broken_local: list[str] = []
                context = browser.new_context(viewport=viewport, color_scheme=scheme)
                _attach_offline_router(context, broken_local)
                page = context.new_page()
                console_errors: list[str] = []
                page_errors: list[str] = []
                page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                for rel in pages:
                    console_errors.clear()
                    page_errors.clear()
                    broken_before = len(broken_local)

                    page.goto(f"{ORIGIN}/{rel}", wait_until="load")
                    page.wait_for_timeout(150)

                    issues = page.evaluate(AUDIT_JS)
                    if console_errors:
                        issues.append(f"console errors: {console_errors[:3]}")
                    if page_errors:
                        issues.append(f"page errors: {page_errors[:3]}")
                    if len(broken_local) > broken_before:
                        issues.append(f"broken local assets: {broken_local[broken_before:]}")

                    if rel == "disclosure-index.html":
                        rows = page.locator("#cat-rows")
                        page.locator("#cat-next").click()
                        if page.locator("#cat-prev").is_disabled():
                            issues.append("service catalogue pagination did not advance")
                        page.locator("#cat-search").fill("SpaceXSI")
                        if "xAI" not in rows.inner_text():
                            issues.append("service alias search failed")
                        page.locator("#cat-search").fill("TypeSafe")
                        page.locator("#cat-filter").select_option(label="Specialist")
                        if "decisions" not in rows.inner_text():
                            issues.append("specialist filter lost the workload")
                        page.locator("#cat-filter").select_option(label="Ranked")
                        if rows.inner_text().strip():
                            issues.append("unranked decision service displayed as ranked")

                    # Dark-mode initial badge guard on disclosure-index.html
                    if label == "desktop-dark" and rel == "disclosure-index.html":
                        bad_initials = page.evaluate("""() => {
                          let bad = 0;
                          for (const el of document.querySelectorAll('.company-logo.initial')) {
                            const s = getComputedStyle(el);
                            if (s.filter && s.filter !== 'none') bad++;
                          }
                          return bad;
                        }""")
                        if bad_initials:
                            issues.append(f"{bad_initials} .company-logo.initial element(s) inverted in dark mode")

                    # Mobile menu section-link check on index.html
                    if label == "mobile-light" and rel == "index.html":
                        menu_btn = page.locator(".site-bar > button")
                        menu_btn.click()
                        sec_links = page.locator("#site-links ul ul a")
                        if sec_links.count() == 0 or not sec_links.first.is_visible():
                            issues.append("mobile menu section links not visible after opening Menu")
                        else:
                            sec_links.first.click()
                            page.wait_for_timeout(100)
                            if menu_btn.get_attribute("aria-expanded") != "false":
                                issues.append("mobile menu did not close after clicking section link")

                    for issue in issues:
                        failures.append(f"[{label}] {rel}: {issue}")

                context.close()
        finally:
            browser.close()

    return failures


def main() -> int:
    failures = run_checks()
    if failures:
        print(f"E2E site check failed ({len(failures)} issue(s)):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"E2E site check passed across {len(_discover_pages())} pages (desktop light/dark + mobile light).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
