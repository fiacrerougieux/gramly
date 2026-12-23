"""Optional offline site checks. Run with Python and Playwright browsers installed."""
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parents[1] / "docs"
BASE = "http://localhost/gramly/"


def serve(route):
    url = route.request.url
    if url.startswith(BASE):
        path = (DOCS / (urlsplit(url).path[len("/gramly/"):] or "index.html")).resolve()
        if path.is_relative_to(DOCS) and path.is_file():
            return route.fulfill(path=path)
    route.abort()


def check(browser):
    errors = []
    page = browser.new_page(has_touch=True, reduced_motion="reduce")
    page.route("**/*", serve)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(5000)
    menu = page.locator(".site-bar button")
    nav = page.locator("#site-links")
    for name in ("index", "calculator", "tools", "gallery", "research", "calibration", "datacenter", "disclosure-index", "label", "copilot"):
        for width in (320, 390, 768, 1088, 1089, 1440):
            page.set_viewport_size({"width": width, "height": 800})
            page.emulate_media(color_scheme="dark" if width % 3 else "light")
            page.goto(BASE + name + ".html")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (name, width)
            if width <= 1088:
                assert not nav.is_visible()
                menu.tap()
            assert nav.is_visible()
            assert nav.evaluate("""nav => [...nav.children].every(a => {
              const r = a.getBoundingClientRect();
              return r.height >= 44 && r.left >= 0 && r.right <= innerWidth &&
                (a.pathname !== location.pathname || !a.hash || document.getElementById(a.hash.slice(1))) &&
                [...nav.children].every(b => {
                  const s = b.getBoundingClientRect();
                  return a === b || r.right <= s.left || r.left >= s.right ||
                         r.top >= s.bottom || r.bottom <= s.top;
                });
            })"""), (name, width)
            if width <= 1088:
                nav.locator("a").first.focus()
                page.keyboard.press("Escape")
                assert not nav.is_visible() and menu.evaluate("b => b === document.activeElement")
        if name != "calculator":
            nav.get_by_text("Calculator", exact=True).click()
            page.wait_for_url(BASE + "calculator.html")
            assert page.locator("#big").inner_text()
        print(name, "layout OK", flush=True)

    page.set_viewport_size({"width": 360, "height": 740})
    page.goto(BASE)
    rows = page.locator(".company:visible")
    total = rows.count()
    for selector in (".company summary img", "#levels img"):
        assert page.locator(selector).count() == total
        assert page.locator(selector).evaluate_all("imgs => imgs.every(img => img.naturalWidth > 0)")
    # Switching theme in place must invert marks on both pale and dark tiles.
    for scheme, normal, reversed_ in (("dark", "invert(1)", "none"), ("light", "none", "invert(1)")):
        page.emulate_media(color_scheme=scheme)
        for selector, expected in ((".company summary img", normal), ('#levels [data-level="0"] img', normal),
                                   ('#levels [data-level="2"] img', reversed_)):
            page.wait_for_function("""([selector, expected]) =>
                getComputedStyle(document.querySelector(selector)).filter === expected""",
                arg=[selector, expected])
    for width, height in [(320, 568), (390, 740), (360, 640)]:
        page.set_viewport_size({"width": width, "height": height})
        bottoms = page.locator("#criteria button").evaluate_all("""buttons => buttons.map(button => {
            button.click();
            return document.querySelector('#criteria').getBoundingClientRect().bottom + scrollY;
        })""")
        assert max(bottoms) <= height, (width, bottoms)
    page.locator('[data-key="location"]').click()
    # Filtering by a level narrows both lists; a logo opens that company's row.
    page.locator('#levels [data-level="3"] > button').click()
    assert 0 < rows.count() < total
    logo = page.locator('#levels [data-level="0"] .logos button').first
    name = logo.get_attribute("title").split(" · ")[0]
    logo.press("Enter")
    assert rows.count() == total
    row = page.locator(".company[open]")
    assert row.locator("strong").inner_text() == name
    assert row.locator(".evidence .selected").get_attribute("data-criterion") == "location"
    assert row.locator("summary").evaluate("el => el === document.activeElement")
    top = row.locator("summary").bounding_box()["y"]
    assert 0 <= top < page.viewport_size["height"], top
    row.locator("summary").click()
    # The filled share of each bar strip equals the published score.
    wrong = page.evaluate("""() => [...document.querySelectorAll('.company')].filter(row => {
        const bars = [...row.querySelectorAll('.strip i')].filter(b => b.dataset.grade !== 'na');
        const widths = getComputedStyle(row.parentElement).getPropertyValue('--bars').match(/[\\d.]+(?=fr)/g).map(Number);
        const filled = bars.reduce((sum, bar, i) => sum + widths[i] * bar.dataset.grade / 3, 0);
        const share = 100 * filled / widths.reduce((a, b) => a + b);
        return widths.length !== bars.length || Math.abs(share - parseFloat(row.querySelector('summary b').textContent)) > 0.51;
    }).length""")
    assert wrong == 0, wrong
    overall = page.locator("#rankings").inner_text()
    page.locator('#order [data-order="criterion"]').click()
    for section in ("#hosts", "#makers"):
        values = page.locator(section + " summary b").all_text_contents()
        assert all(v.endswith("/3") for v in values) and values == sorted(values, reverse=True), section
    page.locator('[data-key="training"]').click()
    assert page.locator("#hosts summary b").first.inner_text().endswith("%")
    page.locator('#order [data-order="score"]').click()
    page.locator('[data-key="location"]').click()
    assert page.locator("#rankings").inner_text() == overall
    findings = set()
    for button in page.locator("#criteria button").all():
        button.click()
        findings.add(page.locator(".lead").inner_text())
        count = sum(map(int, page.locator("#levels .level b").all_text_contents()))
        assert page.locator("#levels img:visible").count() == count
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        for group in page.locator("#levels .level > button:enabled").all():
            group.click()
            assert rows.count() == int(group.locator("b").inner_text())
            group.click()
    assert len(findings) == 8
    page.locator('#search').fill("Nebius")
    assert rows.count() == 1
    rows.first.locator("summary").click()
    assert rows.first.locator("time").first.is_visible()
    page.locator("#reset").click()
    assert rows.count() == total
    page.goto(BASE + "#tools")
    page.wait_for_url(BASE + "calculator.html#tools")
    assert page.locator("#tools h1").bounding_box()["y"] < 300
    assert page.locator("#big").inner_text()
    page.goto(BASE + "research.html")
    runs = page.locator("#meter-plot .run:visible")
    page.locator('#cohort [value="limited"]').click()
    assert runs.count() == 6
    assert "0 of 6" in page.locator("#coverage").inner_text()
    page.locator('#cohort [value="all"]').click()
    page.locator("#units").select_option("joules")
    assert runs.count() == 18
    assert page.locator("#estimator-plot .dots i").count() == 4 * 18
    assert "1 of 18" in page.locator("#coverage").inner_text()
    assert runs.locator("strong").first.inner_text().endswith(" J")
    for summary in page.locator("summary").all():
        summary.focus()
        page.keyboard.press("Enter")
        assert summary.evaluate("s => s.parentElement.open")
    page.goto(BASE)
    menu.focus()
    page.keyboard.press("Enter")
    nav.get_by_text("Calculator", exact=True).click()
    page.wait_for_url(BASE + "calculator.html")
    assert not nav.is_visible()
    output = page.locator("#big")
    page.locator("#out").press("Home")
    low = output.inner_text()
    page.locator("#out").press("End")
    assert low and output.inner_text() != low
    # The provider chart and the select drive the same estimate.
    other = page.locator('.pp[aria-pressed="false"]').first
    provider, before = other.get_attribute("data-p"), output.inner_text()
    other.press("Enter")
    chosen = page.locator('.pp[aria-pressed="true"]')
    assert page.locator("#prov").input_value() == provider == chosen.get_attribute("data-p")
    assert output.inner_text() != before
    assert chosen.evaluate("el => el === document.activeElement")
    page.locator("#imports > summary").click()
    page.locator("#advDemo").click()
    page.locator("#advRun").click()
    assert page.locator("#advKpis").inner_text()
    page.locator("#advInput").fill("not a usage record")
    page.locator("#advRun").click()
    assert not page.locator("#advKpis").inner_text()
    page.goto(BASE + "index.html#limits")
    assert page.locator("#limits").is_visible()
    page.goto(BASE + "index.html#where")
    assert page.locator("#where").is_visible()
    page.goto(BASE + "gallery.html?a=qwen/qwen3-8b&b=mistralai/mistral-7b-instruct#sec-diff")
    page.wait_for_url(BASE + "lab/gallery.html?a=qwen/qwen3-8b&b=mistralai/mistral-7b-instruct#sec-diff")
    assert page.locator("#sel-a").input_value() == "qwen/qwen3-8b"
    cards = page.locator(".mcard:visible")
    total = cards.count()
    page.locator('[data-filter="closed"]').click()
    assert 0 < cards.count() < total
    cards.first.locator("summary").click()
    assert cards.first.locator(".stack").is_visible()
    page.goto(BASE + "label.html")
    with page.expect_download() as result:
        page.locator("#btn-json").click()
    assert json.loads(result.value.path().read_text())
    page.goto(BASE + "calculator.html")
    assert page.locator("#big").inner_text()
    page.goto(BASE + "disclosure-index.html")
    search = page.locator("#co-search")
    rows = page.locator("#co-table tbody tr")
    total = rows.count()
    assert page.locator("#co-table img.company-logo").count() == total
    assert page.locator("#pr-table img.company-logo").count() > 0
    search.fill("absent-company-123456")
    assert rows.count() < total
    search.fill("")
    assert rows.count() == total
    for name, selector, result_id in (
        ("copilot", "#scope", "#report"),
        ("calibration", "#suite-sel", "#suite-desc"),
    ):
        page.goto(BASE + name + ".html")
        result = page.locator(result_id)
        before = result.inner_text()
        page.locator(selector).select_option(index=1)
        assert result.inner_text() != before, name
    page.goto(BASE + "datacenter.html")
    percent = page.locator('#beat-sankey-unit [data-unit="pct"]')
    percent.click()
    assert percent.get_attribute("aria-pressed") == "true"
    for name in ("index", "research"):
        page.goto(BASE + name + ".html")
        page.add_style_tag(content="html { font-size: 200% !important }")
        menu.click()
        assert nav.is_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
        for link in nav.locator("a").all():
            assert link.evaluate("a => a.scrollWidth <= a.clientWidth")
    assert not errors, errors
    page.close()
    static = browser.new_page(java_script_enabled=False, viewport={"width": 320, "height": 680})
    static.route("**/*", serve)
    for name in ("index", "calculator", "tools", "gallery", "research", "calibration", "datacenter", "disclosure-index", "label", "copilot"):
        static.goto(BASE + ("lab/" if name in {"gallery", "label", "calibration", "datacenter"} else "") + name + ".html")
        assert static.locator("#site-links").is_visible()
        assert not static.locator(".site-bar button").is_visible()
        assert static.evaluate("document.documentElement.scrollWidth <= innerWidth")
    static.close()


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        for engine in sys.argv[1:] or ["chromium"]:
            with getattr(playwright, engine).launch() as browser:
                check(browser)
                print(engine, "passed")
