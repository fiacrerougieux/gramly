"""Offline site checks in a real browser: layout, controls and accessibility. CI runs them in Chromium.

    python3 scripts/check_site_browser.py [chromium] [firefox] [webkit]

Needs Playwright and its browsers. Set AXE_JS to the path of axe.min.js, from the axe-core npm package,
to include the accessibility scan. Neither tool ships with Gramly.
"""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parents[1] / "docs"
BASE = "http://localhost/gramly/"
PAGES = ("index", "pages", "calculator", "tools", "research", "losses", "inside", "bibliography", "questions", "evidence", "reporting", "copilot", "compare", "disclosure-index",
         "lab/gallery", "lab/calibration", "lab/datacenter", "lab/label")
WCAG = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]
sys.path.insert(0, str(DOCS.parent))

import label  # noqa: E402
import report  # noqa: E402
from scripts import build_review, inside_model  # noqa: E402

SYNTHETIC_COVERAGE = DOCS.parent / "tests/fixtures/synthetic_supplier_coverage.json"


def serve(route):
    url = route.request.url
    if url.startswith(BASE):
        path = (DOCS / (urlsplit(url).path[len("/gramly/"):] or "index.html")).resolve()
        if path.is_relative_to(DOCS) and path.is_file():
            return route.fulfill(path=path)
    route.abort()


def check_label_download(page):
    """The printed offline command must reproduce the downloaded scenario."""
    with page.expect_download() as result:
        page.locator("#btn-json").click()
    web = json.loads(result.value.path().read_text())
    command = shlex.split(page.locator("#cli-box").inner_text())
    assert command[0] == "grams-label" and command[-3:] == ["--svg", "-o", "label.svg"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert label.main(command[1:-3] + ["--json"]) == 0
    cli = json.loads(buf.getvalue())
    for name in ("spec_version", "estimator_version", "grid_vintage", "model", "provider", "hardware",
                 "serving_regime", "data_quality"):
        assert cli[name] == web[name], (name, cli[name], web[name])
    assert cli["disclosure"]["points"] == web["disclosure_points"]
    assert cli["disclosure"]["max_points"] == web["disclosure_max_points"]
    assert cli["disclosure"]["tier"] == web["disclosure_tier"]
    assert cli["grid_g_per_kwh"]["mid"] == web["grid_mid_g_per_kwh"]
    for js, py in (("session_co2e_g", "per_coding_session"), ("per_1m_uncached_co2e_g", "per_1m_uncached")):
        band = web[js]
        assert math.isclose(band["mid"], band["usage_g_mid"] + band["embodied_g"])
        for stat in ("low", "mid", "high"):
            assert math.isclose(band[stat], cli[py]["total_g_" + stat], abs_tol=.00011, rel_tol=.01)


def check_accessibility(browser, axe):
    """No page may break a WCAG 2.2 A or AA rule that axe can test, on a phone or a desktop, light or dark."""
    found = []
    for scheme in ("light", "dark"):
        for width in (390, 1440):
            page = browser.new_page(viewport={"width": width, "height": 800}, color_scheme=scheme, reduced_motion="reduce")
            page.route("**/*", serve)
            for name in (*PAGES, "supplier notes"):
                if name == "supplier notes":
                    page.route(BASE + "reporting.html", lambda route: route.fulfill(
                        body=build_review.site_page(SYNTHETIC_COVERAGE), content_type="text/html;charset=utf-8"))
                    page.goto(BASE + "reporting.html")
                    select_broader(page)
                    check_supplier_note(page)
                else:
                    page.goto(BASE + name + ".html")
                    if name == "reporting":
                        select_broader(page)
                page.evaluate(axe)
                result = page.evaluate("tags => axe.run(document, {runOnly: tags, resultTypes: ['violations']})", WCAG)
                found += [f"{name} {scheme} {width}px: {v['id']} on {len(v['nodes'])} element(s), first {v['nodes'][0]['target']}"
                          for v in result["violations"]]
            page.close()
    assert not found, "\n" + "\n".join(found)


def check_unconfirmed(page, rows, pending, total):
    """A grade whose page could not be read says so, for whichever company that is."""
    page.locator(".incomplete").press("Enter")
    assert rows.count() == pending
    page.locator("#reset").press("Enter")
    page.locator('[data-key="pue"]').press("Enter")
    failed = page.locator(".grade.flagged").count()
    assert 0 < failed < total
    page.locator(".incomplete").press("Enter")
    assert rows.count() == pending
    name = rows.first.get_attribute("data-name")
    page.locator("#search").fill(name)
    assert rows.count() == 1
    assert any(t.startswith("1 of ") for t in page.locator(".columns h3 span").all_text_contents())
    rows.first.locator(":scope > summary").press("Enter")
    assert rows.first.locator(".retained a").count() == rows.first.locator(".criterion .warning").count()
    review = rows.first.locator(".criterion.selected")
    assert review.locator(".warning").is_visible()
    assert review.locator("time").count() == 2
    assert "Power usage effectiveness" in review.inner_text()
    assert "Pages reviewed" in review.inner_text() and "Unavailable during recheck" in review.inner_text()
    assert "could not be read" in review.inner_text()


def check_evidence(page):
    page.goto(BASE + "evidence.html")
    payload = json.loads((DOCS / "reporting/evidence.json").read_text(encoding="utf-8"))
    summary = payload["routing"]
    top = max(payload["tables"]["providers"], key=lambda p: p["noisy_reduction_mg"])
    for prefix in ("", "equal_", "capped_", "noisy_"):
        page.locator("#assumption").select_option(prefix)
        assert page.locator("#gain").inner_text() == f'{summary[prefix + "reduction_pct"]:.2f}%'
        assert page.locator("#noise").is_visible() == (prefix == "noisy_")
    assert page.locator("#providers tr:visible").first.locator("th").inner_text() == top["provider"]
    assert page.locator(".signals tbody tr").count() == 6
    page.locator("#assumption").select_option("")
    page.locator("#model").select_option("google/gemma-3-27b-it")
    gemma = next(m for m in payload["tables"]["models"] if m["model"] == "google/gemma-3-27b-it")
    nebius = next(r for r in payload["tables"]["by_model"] if r["model"] == gemma["model"] and r["provider"] == "Nebius")
    assert page.locator("#after").inner_text() == f'{gemma["known_mg"]:.2f} mg'
    assert page.locator("#providers tr[data-provider=Nebius] td:last-child span").inner_text() == f'{nebius["reduction_mg"]:.2f}'
    page.locator("#model").select_option("")
    page.locator("#show-all").press("Enter")
    assert page.locator("#providers tr:visible").count() == len(payload["tables"]["providers"])
    page.locator('input[value="active"]').check()
    assert page.locator("#intensity").inner_text() == "8.16"
    assert page.locator("#separate").inner_text() == "1,109.79 kWh"
    page.locator("#source").select_option("mlperf")
    assert page.locator(".catalogue details:visible").count() == payload["allocation"]["busy_runs"]
    page.locator("#factor-search").fill("orfeo-rate-30-extra")
    assert page.locator("#no-factors").is_visible()
    page.locator("#source").select_option("orfeo")
    assert page.locator(".catalogue details:visible").count() == 1
    page.locator(".catalogue details:visible summary").press("Enter")
    assert page.locator("#factor-orfeo-rate-30-extra .factor-detail").is_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def select_broader(page):
    """Check keyboard access to the reference, even on a small screen."""
    service = page.locator(".service").last
    service.locator(":scope > summary").press("Enter")
    kind = service.locator('[data-key="kind"]')
    kind.select_option("broader")
    kind.press("Tab")
    ref = service.get_by_label("Broader statement reference")
    assert ref.evaluate("input => input.required && document.activeElement === input")
    assert service.locator('[data-key="kg"]').is_hidden()
    assert "account footprint" in service.locator(".broader-advice").inner_text()
    assert "broader statement reference" in page.locator("#issues").inner_text()
    ref.fill("Cloud register B")
    page.locator("#confirmed").check()
    assert page.locator("#figure").inner_text() == "20"
    assert page.locator("#allocated").inner_text() == "60 kg"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def check_supplier_note(page):
    """Use a synthetic catalogue to exercise a scoped, keyboard-accessible note."""
    service = page.locator(".service").last
    panel = service.locator(".supplier-note")
    assert panel.is_hidden()
    supplier = service.locator('[data-key="supplier"]')
    supplier.fill("Test Cloud Co.")
    assert panel.is_hidden()
    supplier.fill("Test Cloud Co")
    sku = service.locator('[data-key="service"]')
    sku.fill("Demo API Suite")
    assert "no exact match" in panel.inner_text() and "Hosted inference" not in panel.inner_text()
    sku.fill("Demo API")
    page.locator("#confirmed").check()
    assert "Synthetic Cloud" in panel.inner_text() and "2026-12-26" in panel.inner_text()
    assert "Hosted inference" in panel.inner_text()
    assert "Which third-party runs" in panel.inner_text()
    assert panel.locator("a").first.get_attribute("href") == "https://cloud.example.invalid/statement"
    panel.locator("summary").press("Enter")
    assert panel.locator("dt").count() == 12
    assert "Sources disagree" in panel.inner_text()
    assert "Unknown. Evidence not found" in panel.inner_text()
    assert "Unknown. Source could not be opened" in panel.inner_text()
    assert "not included" not in panel.inner_text().lower()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.locator("#confirmed").is_checked()
    assert service.locator('[data-key="kind"]').input_value() == "broader"
    assert service.get_by_label("Broader statement reference").input_value() == "Cloud register B"
    assert page.locator("#figure").inner_text() == "20"


def check_offline_review(browser):
    """Open the standalone file with a synthetic export. It must make no requests."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "procurement_review.html"
        proc = {"is_modelled": True, "schema_version": "1.3.0", "totals": {"calls": 1},
                "reporting_period": {"first": "2026-11-01", "last": "2026-11-30"},
                "by_provider": [{"provider": "Example API", "calls": 1, "usage_co2e_kg_mid": 8}]}
        path.write_text(report.render_procurement_review(proc), encoding="utf-8")
        # WebKit's offline emulation blocks even file:// navigation. Block network
        # requests at the route instead and keep the unexpected-request assertion.
        webkit = browser.browser_type.name == "webkit"
        page = browser.new_page(viewport={"width": 320, "height": 700}, offline=not webkit)
        if webkit:
            page.route("**/*", lambda route: route.continue_() if route.request.url == path.as_uri() else route.abort())
        events = []
        page.on("request", lambda req: events.append(req.url) if req.url != path.as_uri() else None)
        page.on("pageerror", lambda error: events.append(str(error)))
        page.set_default_timeout(5000)
        page.goto(path.as_uri())
        assert "Example API" in page.locator(".service-name").inner_text()
        page.locator("#example").press("Enter")
        select_broader(page)
        page.locator(".service > summary").last.press("Enter")
        page.emulate_media(media="print")
        page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
        assert page.locator('[data-key="reference"]').last.is_hidden()
        assert page.locator(".print-reference").last.is_visible()
        assert page.locator(".print-reference").last.inner_text() == "Cloud register B"
        assert "Inside a broader total" in page.locator(".service-status").last.inner_text()
        page.evaluate("window.dispatchEvent(new Event('afterprint'))")
        # Exercise the same standalone builder with test-only public records.
        page.emulate_media(media="screen")
        template = Path(folder) / "template.html"
        template.write_text(build_review.template(build_review.site_page(SYNTHETIC_COVERAGE)), encoding="utf-8")
        path.write_text(report._standalone_html(proc, template, "procurement-data"), encoding="utf-8")
        page.reload()
        page.locator("#example").press("Enter")
        select_broader(page)
        check_supplier_note(page)
        with page.expect_download() as downloaded:
            page.locator("#letter").press("Enter")
        letter = downloaded.value.path().read_text(encoding="utf-8")
        assert "Which third-party runs" in letter and "Cloud register B" not in letter
        page.locator('[data-key="supplier"]').last.fill("Test Cloud Co.")
        assert page.locator(".supplier-note").last.is_hidden()
        assert not events, events
        page.close()


def check_review(page):
    """Exercise actual imports, editing and export in the browser, including failure paths."""
    page.goto(BASE + "tools.html")
    page.locator('main a[href="./reporting.html"]').click()
    page.wait_for_url(BASE + "reporting.html")
    assert page.locator("#figure").inner_text() == "20"
    assert page.locator("#allocated").inner_text() == "60 kg"
    assert page.locator("#remaining").inner_text() == "40 kg"
    page.locator(".service > summary").first.press("Enter")
    assert page.locator('[data-key="estimate_kg"]').first.input_value() == "8"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as downloaded:
        page.locator("#template").click()
    template = json.loads(downloaded.value.path().read_text(encoding="utf-8"))
    assert template["example"] and len(template["lines"]) == 1 and template["lines"][0]["kg"] == ""
    for button, marker in (("#letter", "SYNTHETIC EXAMPLE"), ("#register", '"draft"')):
        with page.expect_download() as downloaded:
            page.locator(button).click()
        text = downloaded.value.path().read_text(encoding="utf-8")
        assert marker in text and "Example API" in text and "Example Cloud" not in text
    statement = DOCS.parent / "fixtures/usage/reporting/statement.json"
    page.locator("#statement-file").set_input_files(statement)
    page.locator("#imports summary").wait_for()
    assert page.locator("#figure").inner_text() == "Pending"
    assert not page.locator("#confirmed").is_checked()
    page.locator("#confirmed").check()
    assert page.locator("#figure").inner_text() == "95"
    page.locator("#trigger").fill("95")
    assert "could reach" in page.locator("#verdict").inner_text()
    page.locator("#trigger").fill("100")
    with page.expect_download() as downloaded:
        page.locator("#save-json").click()
    saved = downloaded.value.path()
    result = json.loads(saved.read_text(encoding="utf-8"))
    assert result["result"]["status"] == "below_with_limits"
    assert len(result["imports"][0]["hash"]) == 64
    page.locator("#clear").click()
    assert page.locator("#empty").is_visible()
    page.locator("#open-file").set_input_files(saved)
    page.locator("#imports summary").wait_for()
    assert page.locator("#figure").inner_text() == "95"
    page.locator("#statement-file").set_input_files(statement)
    page.locator("#message").wait_for()
    assert "Duplicate" in page.locator("#message").inner_text()
    assert page.locator("#figure").inner_text() == "95"
    with page.expect_download() as downloaded:
        page.locator("#save-csv").click()
    assert "below_with_limits" in downloaded.value.path().read_text(encoding="utf-8")
    page.locator(".service > summary").first.click()
    page.locator('[data-key="kind"]').first.select_option("overlap")
    assert page.locator("#figure").inner_text() == "Pending"
    assert "overlap" in page.locator("#issues").inner_text()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    # Check that changing the power boundary removes the overhead multiplier.
    page.reload()
    service = page.locator(".service").last
    service.locator(":scope > summary").click()
    service.locator('[data-key="kind"]').select_option("power")
    service.locator('[data-key="power_scope"]').select_option("it")
    for field, value in (("maximum_kw", "1"), ("hours", "50"), ("maximum_pue", "1.4"),
                         ("maximum_g_per_kwh", "500"), ("reference", "B-11"), ("method", "test v1"),
                         ("issued", "2026-12-05")):
        service.locator(f'[data-key="{field}"]').fill(value)
    page.locator("#confirmed").check()
    assert page.locator("#figure").inner_text() == "95"
    service.locator('[data-key="power_scope"]').select_option("facility")
    assert service.locator('[data-key="maximum_pue"]').is_hidden()
    assert not page.locator("#confirmed").is_checked()
    page.locator("#confirmed").check()
    assert page.locator("#figure").inner_text() == "85"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.reload()
    select_broader(page)
    with page.expect_download() as downloaded:
        page.locator("#letter").press("Enter")
    text = downloaded.value.path().read_text(encoding="utf-8")
    assert "inference share" in text and "Cloud register B" not in text
    with page.expect_download() as downloaded:
        page.locator("#save-json").press("Enter")
    saved = downloaded.value.path()
    page.locator("#clear").click()
    page.locator("#open-file").set_input_files(saved)
    page.locator(".service > summary").last.press("Enter")
    assert page.get_by_label("Broader statement reference").input_value() == "Cloud register B"
    assert page.locator("#figure").inner_text() == "20"
    page.locator('[data-key="output_tokens"]').last.fill("")
    page.locator("#confirmed").check()
    assert page.locator("#figure").inner_text() == "Pending"
    assert "both token counts" in page.locator("#issues").inner_text()


def check_calculator(page):
    """The page itself, not only the estimator it loads, shows Python's grams and names the lower option."""
    tc = inside_model.tc
    page.goto(BASE + "calculator.html")
    big, forecast = page.locator("#big"), page.locator("#fullForecast")
    assert "depending on server load" in big.inner_text() and not forecast.is_visible()
    page.locator("#model").select_option(str(page.evaluate("MODELS.findIndex(m => m[0] === `Llama 3.1 8B`)")))
    page.locator("#hw").evaluate("e=>{e.value='b200';e.dispatchEvent(new Event('input',{bubbles:true}))}")
    for load, words in (("busy", "server is full"), ("moderate", "moderately busy"), ("light", "server is quiet")):
        page.locator("#load").select_option(load)
        assert words in big.inner_text() and page.locator("#loads li.on").count() == 1
        assert forecast.is_visible() == (load == "busy")
        if load == "busy":
            profile, site = tc.SERVER_PROFILES["b200-llama3.1-8b-server"], page.evaluate("(p => [p.pueBand[0], gridBand(p).lo])(PROV[document.getElementById('prov').value])")
            low = float(re.search(r"chips: ([\d.]+) mg", forecast.inner_text())[1])  # Wh times g/kWh is mg
            cleanest = profile["watts"] * profile["output"] / profile["output_tps"] / 3600 * site[0] * site[1]
            assert abs(low * tc.SERVER_SPREAD["server_forecast"] / cleanest - 1) < .06, (low, cleanest)
    # The question goes away when no load reading applies, so it can't be answered and ignored.
    load = page.locator("#load")
    assert load.is_visible()
    set_control = "([id, v]) => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event('input', {bubbles: true})); }"
    groq = page.evaluate("String(PROV.findIndex(p => p.name === 'Groq'))")
    page.evaluate(set_control, ["hw", "auto"])
    for control, value in (("reg", "interactive"), ("prov", groq)):
        before = page.locator("#" + control).input_value()
        page.evaluate(set_control, [control, value])
        assert not load.is_visible() and "server is" not in big.inner_text(), control
        page.evaluate(set_control, [control, before])
        assert load.is_visible()
    page.goto(BASE + "calculator.html")

    def choose(**values):
        """Move the real controls. A menu is set by the model or provider name in its text."""
        page.evaluate("""values => { for (const [id, value] of Object.entries(values)) {
          const el = document.getElementById(id), option = [...el.options || []].find(o => o.textContent.trim().startsWith(value));
          if (el.options && !option && ![...el.options].some(o => o.value === value)) throw Error(id + " has no " + value);
          el.value = option ? option.value : value;
          el.dispatchEvent(new Event("input", {bubbles: true}));
        } }""", values)

    def mg(text, after=""):
        number, unit = re.search(re.escape(after) + r"\s*([\d.,]+) (mg|g)\b", text).groups()
        return float(number.replace(",", "")) * (1000 if unit == "g" else 1)

    names = {m: page.evaluate("id => MODELS.find(m => m[1] === id)[0]", m) for m in (
        "openai/gpt-oss-120b", "meta-llama/llama-3.3-70b-instruct", "deepseek/deepseek-r1", "meta-llama/llama-3.1-8b-instruct", "meta-llama/llama-3.1-405b-instruct")}
    cases = (("openai/gpt-oss-120b", "h100", 1500, 0, 500, 40), ("meta-llama/llama-3.3-70b-instruct", "b200", 500, 6000, 800, 40),
             ("meta-llama/llama-3.1-8b-instruct", "h100", 1500, 0, 500, 10), ("deepseek/deepseek-r1", "h200", 30000, 0, 4000, 40))
    for model, chip, fresh, cached, out, speed in cases:
        with tc.grid.offline_mode(pinned=True):
            want = tc.footprint({"model": model, "provider_name": "DeepInfra", "native_tokens_prompt": fresh + cached, "native_tokens_cached": cached,
                                 "native_tokens_completion": out, "generation_time": round(out / speed * 1000)}, hardware=chip)
        choose(model=names[model], prov="DeepInfra", hw=chip, inp=str(fresh), cac=str(cached), out=str(out), tps=str(speed))
        page.evaluate("document.getElementById('cmpSyncA').click()")
        made, total = 1000 * want.embodied_g, 1000 * (want.usage_g_mid + want.embodied_g)
        shown = {"headline": mg(page.locator("#central").text_content(), "middle"), "card": mg(page.locator("#cmpKpiA .cmp-kpi").nth(1).locator(".v").text_content())}
        assert all(abs(x / total - 1) < .06 for x in shown.values()), (model, shown, total)
        assert abs(mg(page.locator("#cmpMetaA").text_content(), "Embodied") / made - 1) < .06, (model, page.locator("#cmpMetaA").text_content(), made)
        speed_text = page.locator("#tpsv").text_content()
        assert abs(float(re.search(r"([\d.]+) s$", speed_text)[1]) - out / speed) <= 1, speed_text
    # The same job on a small and a very large model has a clear winner, whichever side it is on.
    small, large = names["meta-llama/llama-3.1-8b-instruct"], names["meta-llama/llama-3.1-405b-instruct"]
    for a, b in ((small, large), (large, small)):
        choose(inp="1500", cac="0", out="500", tps="40", cmpMa=a, cmpMb=b)
        choose(cmpPa="DeepInfra", cmpPb="DeepInfra", cmpHa="h100", cmpHb="h100")
        wins = ["Lower carbon" in page.locator("#cmpTag" + side).text_content() for side in "AB"]
        assert wins == [a == small, b == small], (a, b, wins)


def check_bibliography(page):
    """Search narrows the list and says so, a tick survives a reload, and a start link lands on its paper."""
    page.goto(BASE + "bibliography.html")
    page.evaluate("localStorage.clear()")
    page.reload()
    total = page.locator(".papers > li:visible").count()
    page.locator("#q").fill("nvidia-smi yang")
    assert page.locator(".papers > li:visible").count() == 1 and page.get_by_text("1 paper matches.").wait_for() is None
    page.locator("#q").fill("no such paper")
    assert page.locator(".papers > li:visible").count() == 0 and page.get_by_text("No papers match").wait_for() is None
    page.locator("#q").fill("")
    page.locator("#kind").select_option("full")
    assert 0 < page.locator(".papers > li:visible").count() < total and page.locator(".papers > li:visible:not([data-kind~=full])").count() == 0
    last = page.locator(".papers > li:visible .tick input").last
    last.check()
    assert last.evaluate("b => b.getBoundingClientRect().top > 0 && b.getBoundingClientRect().top < innerHeight"), "a tick must not scroll away"
    last.uncheck()
    page.locator("#all").click()
    assert page.locator(".papers > li:visible").count() == total
    page.locator(".papers > li .tick input").first.check()
    page.reload()
    assert page.locator(".papers > li .tick input").first.is_checked()
    page.locator("#unread").check()
    assert page.locator(".papers > li:visible").count() == total - 1
    page.locator("#unread").uncheck()
    page.evaluate("localStorage.clear()")
    page.locator("#q").fill("no such paper")
    page.evaluate("document.querySelector('.first a').click()")
    assert page.locator(page.locator(".first a").first.get_attribute("href")).is_visible()


def check_inside(page):
    """Every model fills its drawings, and the sliders move the parts they should."""
    page.goto(BASE + "inside.html")
    number = lambda selector: float(re.search(r"[\d.,]+", page.locator(selector).first.inner_text())[0].replace(",", ""))  # noqa: E731
    page.set_viewport_size({"width": 1280, "height": 800})
    for link in page.locator('nav a[href*="inside.html#"], figcaption a[href^="#"]').evaluate_all("all => all.map(a => a.hash)"):
        page.evaluate("hash => { location.hash = ''; location.hash = hash; }", link)
        page.wait_for_timeout(50)
        assert page.evaluate("""hash => {
          const top = document.querySelector(hash).getBoundingClientRect().top, bar = document.querySelector('#dials').getBoundingClientRect();
          return hash === '#token' || top >= bar.bottom || top < bar.top;
        }""", link), link
    for model in page.locator("#model option").evaluate_all("all => all.map(o => o.value)"):
        page.select_option("#model", model)
        for context, users in (("0", "0"), ("7", "8"), ("5", "6")):
            page.locator("#context").fill(context)
            page.locator("#users").fill(users)
            # The drawing says what Python says, to the two figures shown.
            p = inside_model.profile(model)
            by, at = p["users"][int(users)], p["contexts"][int(context)]
            total = by["weights"] + by["extra"] + p["maths"] + at["cache"]
            for selector, value in (("#total", total), ("#parts .sub", by["weights"]), ("#prompt-rows li:last-child .bar span", total * inside_model.ANSWER / 3600))[:3 if "prompt" in at else 2]:
                assert abs(number(selector) / value - 1) < .06, (model, context, users, selector)
            words = page.evaluate("""() => {
              const size = text => [...text.matchAll(/([\\d.,]+) (TB|GB|MB)/g)].map(m => +m[1].replace(',', '') * {TB: 1000, GB: 1, MB: .001}[m[2]]);
              const of = id => document.getElementById(id).textContent, rows = [...document.querySelectorAll('#stack i')];
              return {notes: size(of('notes-text')), weights: size(of('weights-text')), memory: size(of('memory')),
                range: of('range').match(/[\\d.,]+/g).slice(0, 2).map(v => +v.replace(',', '')),
                layers: rows.map(r => [+r.style.getPropertyValue('--v'), +r.style.getPropertyValue('--r'), r.offsetWidth / r.parentElement.clientWidth]),
                legend: [...document.querySelectorAll('#parts li')].map(li => [li.firstElementChild.className, li.querySelector('div').childNodes[1].textContent.trim()])};
            }""")
            near = lambda found, want: abs(found / want - 1) < .06  # noqa: E731
            sparse = model in inside_model.SPARSE
            assert near(words["notes"][0], at["stored" if sparse else "gb"]) and (not sparse or near(words["notes"][1], at["gb"])), (model, context)
            if p["experts"]:
                gb = p["always_gb"] + by["share"] * (p["weights_gb"] - p["always_gb"])
                assert near(words["weights"][0], p["always_gb"]) and near(words["weights"][1], gb), (model, users)
                assert not p["aside_gb"] or near(words["weights"][2], p["aside_gb"]), model
            assert near(words["memory"][0], (at["stored"] + p["summary_gb"]) * inside_model.USERS[int(users)]) and near(words["memory"][1], p["weights_gb"]), (model, context, users)
            fixed = 0 if p["read"] else at["cache"]
            assert all(near(found, (total - fixed) * band + fixed) for found, band in zip(words["range"], p["band"], strict=True)), (model, context, users)
            most = max(b for pair in p["contexts"][-1]["bars"].values() for b in pair)
            for kind, (v, r, drawn) in zip(p["layers"], words["layers"], strict=True):
                stored, read = at["bars"][kind]
                wide = max(stored, read)
                assert abs(v - wide / most) < .001 and abs(r - (read / wide if wide else 0)) < .001, (model, kind)
                assert kind == "L" or abs(drawn - v) < .03, (model, kind, drawn, v)
            told = page.locator("#reading").inner_text()
            held = p["weights_gb"] + (at["stored"] + p["summary_gb"]) * inside_model.USERS[int(users)]
            assert f"at least {math.ceil(held / inside_model.tc.GPU_MEM_GB)} H100 chip" in page.locator("#memory").inner_text(), (model, context, users)
            known = {"reading weights": by["weights"], "maths and the rest": p["maths"], "reading notes": at["cache"]}
            assert f"{max(known, key=known.get)} costs the most" in told, (model, context, users)
            assert not p["experts"] or page.locator("#grid .on").count() == round(by["share"] * p["experts"][0]), (model, users)
            for chart, sums in (("#by-context", [by["weights"] + by["extra"] + p["maths"] + c["cache"] for c in p["contexts"]]),
                                ("#by-users", [b["weights"] + b["extra"] + p["maths"] + at["cache"] for b in p["users"]])):
                tops = page.locator(f"{chart} .columns li > b").all_inner_texts()
                assert all(near(float(top.replace(",", "")), want) for top, want in zip(tops, sums, strict=True)), (model, chart)
            if "prompt" in at:
                rows = page.locator("#prompt-rows .bar span").all_inner_texts()
                for row, want in zip(rows, (sum(at["prompt"]), sum(at["cached"])), strict=False):
                    assert near(float(row.split()[0].replace(",", "")), want / 3600), (model, context, row)
            names = {"use": "Reading weights", "maths": "Maths and the rest", "extra": "Unexplained", "cache": "Reading notes"}
            assert all(names[cls] == name for cls, name in words["legend"]), words["legend"]
            shown = page.locator("#reading-chart li > div").evaluate_all("all => all.map(d => [...d.children].map(s => +s.querySelector('b').textContent))")
            for (reading, ours), row in zip(shown, p["read"], strict=False):
                assert near(reading, row["j"]) and near(ours, row["ours"]), (model, row["users"])
            # Whatever the total, the parts fill the bar and each column.
            assert not told.count("undefined") and ("one person" in told) <= (users == "0"), (model, context, users)
            assert page.locator("#by-prompt").is_visible() == ("prompt" in at) != page.locator("#no-prompt").is_visible(), model
            assert page.locator("#by-reading").is_visible() != page.locator("#no-reading").is_visible(), model
            assert page.evaluate("""() => {
              const box = document.querySelector('#split'), last = box.lastElementChild;
              return Math.abs(box.getBoundingClientRect().right - last.getBoundingClientRect().right) < 1 &&
                [...document.querySelectorAll('#by-users .columns li > div')].every(d => d.firstElementChild.offsetTop - d.offsetTop < 2);
            }"""), (model, context, users)
    # Fonts differ between systems, so leave room for one that is wider than this computer's.
    page.add_style_tag(content=".columns b{letter-spacing:.08em}")
    for width in (320, 390, 430, 1280):
        page.set_viewport_size({"width": width, "height": 800})
        for model in ("qwen/qwen3-30b-a3b", "meta-llama/llama-3.1-8b-instruct", "moonshotai/kimi-k3.1-pro"):
            page.select_option("#model", model)
            assert page.locator(".columns b").evaluate_all("""all => all.filter(b => b.offsetParent).every(b => b.getClientRects().length === 1 && b.scrollWidth <= b.clientWidth + 1 &&
              b.getBoundingClientRect().top >= b.closest('ol').getBoundingClientRect().top - 1)"""), (width, model)
    page.set_viewport_size({"width": 320, "height": 800})
    page.locator("#context").fill("7")
    page.locator("#users").fill("8")
    assert page.locator(".columns .now").evaluate_all("""all => all.length === 2 && all.every(li => {
      const box = li.closest('.scroll').getBoundingClientRect(), own = li.getBoundingClientRect();
      return own.left >= box.left - 1 && own.right <= box.right + 1;
    })""")
    page.set_viewport_size({"width": 1280, "height": 800})
    page.select_option("#model", "openai/gpt-oss-120b")
    page.locator("#users").fill("0")
    assert page.locator("#grid .on").count() == 4
    page.locator("#users").fill("8")
    assert page.locator("#grid .on").count() > 80
    assert page.locator("#stack i").count() == 36


def check(browser):
    errors = []
    page = browser.new_page(has_touch=True, reduced_motion="reduce")
    page.route("**/*", serve)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(5000)
    menu = page.locator(".site-bar button")
    nav = page.locator("#site-links")
    for name in ("index", "pages", "calculator", "tools", "gallery", "research", "losses", "inside", "bibliography", "questions", "evidence", "reporting", "calibration", "datacenter", "disclosure-index", "label", "copilot", "compare"):
        for width in (320, 390, 768, 1216, 1217, 1440):
            page.set_viewport_size({"width": width, "height": 800})
            page.emulate_media(color_scheme="dark" if width % 3 else "light")
            page.goto(BASE + name + ".html")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (name, width)
            phone = width <= 1216
            if phone:
                assert not nav.is_visible()
                menu.tap()
                assert nav.locator("details[open]").count() == (name != "pages"), (name, width)
            else:
                assert not menu.is_visible() and nav.locator("details:not([open])").count() == 0
                bar = page.locator(".site-bar").bounding_box()
                assert bar["x"] == bar["y"] == 0 and page.locator("main").bounding_box()["x"] >= bar["width"], (name, width)
                assert nav.locator("[aria-current]").evaluate(
                    "a => a.getBoundingClientRect().bottom <= innerHeight"), (name, width)
            assert nav.is_visible()
            assert nav.evaluate("""(nav, height) => [...nav.querySelectorAll('a, summary')].filter(a => a.checkVisibility()).every((a, _, all) => {
              const r = a.getBoundingClientRect();
              return r.height >= height && r.left >= 0 && r.right <= innerWidth && a.scrollWidth <= a.clientWidth &&
                (a.pathname !== location.pathname || !a.hash || document.getElementById(a.hash.slice(1))) &&
                all.every(b => {
                  const s = b.getBoundingClientRect();
                  return a === b || r.right <= s.left || r.left >= s.right ||
                         r.top >= s.bottom || r.bottom <= s.top ||
                         (height < 44 && (a.closest('p') || b.closest('p')));  // stays put while the list scrolls
                });
            })""", 44 if phone else 28), (name, width)
            if phone:
                nav.locator("summary").first.focus()
                page.keyboard.press("Escape")
                assert not nav.is_visible() and menu.evaluate("b => b === document.activeElement")
        if name != "calculator":
            nav.get_by_text("Request calculator", exact=True).click()
            page.wait_for_url(BASE + "calculator.html")
            assert page.locator("#big").inner_text()
        print(name, "layout OK", flush=True)

    # A folded group stays folded on the next page, unless it holds that page.
    page.goto(BASE + "pages.html")
    for group in ("Rankings", "Tools"):
        nav.locator("summary", has_text=group).press("Enter")
    page.goto(BASE + "calculator.html")
    assert nav.locator("details:not([open]) summary").all_text_contents() == ["Rankings"]
    # WebKit on macOS uses Option-Tab to include links in keyboard navigation.
    key = "Alt+Tab" if sys.platform == "darwin" and browser.browser_type.name == "webkit" else "Tab"
    page.keyboard.press(key)
    assert page.locator(".skip-link").evaluate("a => a === document.activeElement && a.getBoundingClientRect().left >= 0")
    page.evaluate("localStorage.clear()")

    page.set_viewport_size({"width": 360, "height": 740})
    check_evidence(page)
    check_review(page)
    check_offline_review(browser)
    page.goto(BASE)
    rows = page.locator(".company:visible")
    total_companies = total = rows.count()
    assert not page.locator(".breakdown").evaluate("d => d.open")
    page.locator(".breakdown > summary").press("Enter")
    assert page.locator("#levels").is_visible()
    for selector in (".company summary img", "#levels img"):
        assert page.locator(selector).count() == total
        assert page.locator(selector).evaluate_all("imgs => imgs.every(img => img.naturalWidth > 0)")
    # Switching theme in place must invert marks on both pale and dark tiles.
    # WebKit can defer restyling a hidden logo until its group is revealed.
    reveal = page.locator('#levels [data-level="0"] .more')
    reveal.press("Enter")
    assert page.locator('#levels [data-level="0"] img').first.is_visible()
    for scheme, normal, reversed_ in (("dark", "invert(1)", "none"), ("light", "none", "invert(1)")):
        page.emulate_media(color_scheme=scheme)
        for selector, expected in ((".company summary img", normal), ('#levels [data-level="0"] img', normal),
                                   ('#levels [data-level="2"] img', reversed_)):
            page.wait_for_function("""([selector, expected]) =>
                getComputedStyle(document.querySelector(selector)).filter === expected""",
                arg=[selector, expected])
    reveal.press("Enter")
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
    page.locator('#levels [data-level="0"] .more').press("Enter")
    logo = page.locator('#levels [data-level="0"] .logos button:not(.more):visible').first
    name = logo.get_attribute("title").split(" · ")[0]
    logo.press("Enter")
    assert rows.count() == total
    row = page.locator(".company[open]")
    # WebKit and Chromium insert different line breaks before the subtitle.
    label = row.locator(":scope > summary strong span")
    assert label.evaluate("el => el.firstChild.textContent + ', ' + el.querySelector('small').textContent") == name
    assert row.locator(".evidence .selected").get_attribute("data-criterion") == "location"
    assert row.locator(":scope > summary").evaluate("el => el === document.activeElement")
    top = row.locator(":scope > summary").bounding_box()["y"]
    assert 0 <= top < page.viewport_size["height"], top
    row.locator(":scope > summary").click()
    # The filled share of each bar strip equals the published score.
    wrong = page.evaluate("""() => [...document.querySelectorAll('.company')].filter(row => {
        const bars = [...row.querySelectorAll('.strip i')].filter(b => b.dataset.grade !== 'na');
        const widths = getComputedStyle(row.parentElement).getPropertyValue('--bars').match(/[\\d.]+(?=fr)/g).map(Number);
        const filled = bars.reduce((sum, bar, i) => sum + widths[i] * bar.dataset.grade / 3, 0);
        const share = 100 * filled / widths.reduce((a, b) => a + b);
        return widths.length !== bars.length || Math.abs(share - parseFloat(row.querySelector('summary b').textContent)) > 0.51;
    }).length""")
    assert wrong == 0, wrong
    for section, size in (("#hosts", 6), ("#makers", 8)):
        assert page.locator(section + " .percent .direction").is_visible()
        key = page.locator(section + " .bar-key")
        key.locator("summary").press("Enter")
        assert key.locator("div span:visible").count() == size
        key.locator("summary").press("Escape")
        assert not key.locator("div").is_visible()
    overall = page.locator("#rankings").inner_text()
    page.locator('#order [data-order="criterion"]').click()
    for section in ("#hosts", "#makers"):
        assert page.locator(section + " .measure .direction").is_visible()
        assert not page.locator(section + " .percent .direction").is_visible()
        values = page.locator(section + " .company > summary .grade").all_text_contents()
        assert all(v.endswith("/3") for v in values) and values == sorted(values, reverse=True), section
    page.locator('[data-key="training"]').click()
    assert page.locator("#hosts .company > summary b").first.inner_text().endswith("%")
    assert page.locator("#hosts .measure > span").inner_text() == "N/A"
    assert page.locator("#hosts .percent .direction").is_visible()
    assert page.locator("#makers .measure .direction").is_visible()
    assert not page.locator("#hosts .criterion.selected").count()
    page.locator('#order [data-order="score"]').click()
    page.locator('[data-key="location"]').click()
    assert page.locator("#rankings").inner_text() == overall
    findings = set()
    for button in page.locator("#criteria button").all():
        button.click()
        findings.add(page.locator(".lead").inner_text())
        full, two, one, zero = map(int, page.locator("#levels .level b").all_text_contents())
        count = full + two + one + zero
        assert page.locator(".distribution").text_content() == f"{zero} none · {one} at 1/3 · {two} at 2/3 · {full} full"
        assert page.locator(".scope").text_content() == ("Both rankings" if count == total else "Model makers")
        assert page.locator("#levels img").count() == count
        for more in page.locator("#levels .more:visible").all():
            more.press("Enter")
            assert more.get_attribute("aria-expanded") == "true"
        assert page.locator("#levels img:visible").count() == count
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        for group in page.locator("#levels .level > button:enabled").all():
            group.click()
            assert rows.count() == int(group.locator("b").inner_text())
            group.click()
    assert len(findings) == 8
    page.locator('[data-key="per_request_energy"]').click()
    page.locator('#search').fill("Nebius")
    assert rows.count() == 1
    rows.first.locator(":scope > summary").click()
    assert rows.first.locator("time").first.is_visible()
    page.locator("#reset").click()
    assert rows.count() == total
    page.locator("#type").select_option("neocloud")
    assert 0 < rows.count() < total
    assert rows.evaluate_all("rows => rows.every(r => r.dataset.type === 'neocloud')")
    assert not page.locator("#other-models").is_visible()
    page.locator("#reset").click()
    assert rows.count() == total and page.locator("#type").input_value() == ""
    page.locator("#search").fill("Llama 4 Maverick")
    assert rows.count() == 0 and page.locator("#other-models tbody tr:visible").count() == 1
    page.locator("#search").fill("no-such-model-xyz")
    assert "No matches" in page.locator("#matches").inner_text()
    assert not page.locator("#other-models").is_visible()
    page.locator("#reset").press("Enter")
    assert rows.count() == total and page.locator("#search").evaluate("el => el === document.activeElement")

    pending = page.locator(".company .pending").count()
    if pending:  # none once every page has been read
        check_unconfirmed(page, rows, pending, total)
    page.goto(BASE + "#company-crusoe-location")
    review = page.locator("#company-crusoe-location")
    assert review.locator("blockquote").is_visible()
    assert review.locator("a").first.get_attribute("href").startswith("https://")
    assert page.locator('[data-key="location"]').get_attribute("aria-pressed") == "true"
    assert review.locator("summary").evaluate("s => s === document.activeElement")
    assert page.locator("#company-crusoe").is_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.reload()
    assert review.locator("blockquote").is_visible()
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
    for summary in page.locator("main summary").all():
        summary.focus()
        page.keyboard.press("Enter")
        assert summary.evaluate("s => s.parentElement.open")
    page.goto(BASE)
    menu.focus()
    page.keyboard.press("Enter")
    nav.locator("summary", has_text="Tools").press("Enter")
    nav.get_by_text("Request calculator", exact=True).click()
    page.wait_for_url(BASE + "calculator.html")
    assert not nav.is_visible()
    output = page.locator("#big")
    page.locator("#out").press("Home")
    low = output.inner_text()
    page.locator("#out").press("End")
    assert re.search(r"\d", low) and output.inner_text() != low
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
    check_label_download(page)
    page.locator("#sel-prov").select_option(label="Azure · Global Standard")
    page.locator("#sel-hw").select_option("h100")
    page.locator("#sel-reg").select_option("large_ep")
    check_label_download(page)
    page.locator("#chk-served").check()
    missing = page.evaluate("MODELS.findIndex(m => !PROV.some(p => p.serves?.m.includes(m[1])))")
    if missing >= 0:
        page.locator("#sel-model").select_option(str(missing))
        assert "No checked endpoint" in page.locator("#rfp-verdict").inner_text()
        assert page.locator("#btn-rfp-csv").is_disabled()
        page.locator("#chk-served").uncheck()
        assert page.locator("#btn-rfp-csv").is_enabled()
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
        for link in nav.locator("a:visible, summary").all():
            assert link.evaluate("a => a.scrollWidth <= a.clientWidth")
        # A company name squeezed into a sliver breaks one letter per line without widening the page.
        assert page.locator(".company > summary strong").evaluate_all("names => names.every(n => n.clientWidth >= 150)"), name
    check_inside(page)
    check_bibliography(page)
    check_calculator(page)
    assert not errors, errors
    page.close()
    static = browser.new_page(java_script_enabled=False, viewport={"width": 320, "height": 680})
    static.route("**/*", serve)
    for name in ("index", "pages", "calculator", "tools", "gallery", "research", "losses", "inside", "bibliography", "questions", "evidence", "reporting", "calibration", "datacenter", "disclosure-index", "label", "copilot", "compare"):
        static.goto(BASE + ("lab/" if name in {"gallery", "label", "calibration", "datacenter"} else "") + name + ".html")
        assert static.locator("#site-links").is_visible()
        assert not static.locator(".site-bar button").is_visible()
        assert static.evaluate("document.documentElement.scrollWidth <= innerWidth")
    static.goto(BASE)
    assert static.locator(".company").count() == total_companies
    assert not static.locator("#criteria").is_visible()
    static.locator("#company-crusoe > summary").press("Enter")
    static.locator("#company-crusoe-location > summary").press("Enter")
    assert static.locator("#company-crusoe-location blockquote").is_visible()
    assert static.locator("#company-crusoe-location time").first.is_visible()
    assert static.evaluate("document.documentElement.scrollWidth <= innerWidth")
    static.close()


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        for engine in sys.argv[1:] or ["chromium"]:
            with getattr(playwright, engine).launch() as browser:
                check(browser)
                if axe := os.environ.get("AXE_JS"):
                    check_accessibility(browser, Path(axe).read_text(encoding="utf-8"))
                    print(engine, "accessibility OK")
                print(engine, "passed")
