# Packaging the estimator and keeping one source of truth for Python and JS maths

Research date: 13 Dec 2026. Repo facts were read from the local checkout at commit 02ceed0 (v0.4.0). Nothing in the repo was changed.

**Current setup (from reading the repo):**
- Flat top-level modules: `token_carbon.py` (2,507 lines), `router.py` (2,540), `grid.py`, `advisor.py`, `report.py`, `provenance.py`, `usage_import.py`. Tests are `test_*.py` at the root. There is no `pyproject.toml`.
- `token_carbon.py` holds `__version__ = "0.4.0"` (line 32). It loads data through `DATA = Path(__file__).parent / "data"`, and `data/` is about 4.9 MB.
- The core imports only the standard library (`json`, `math`, `statistics`, `urllib`, `dataclasses`) plus the sibling `grid` module.
- `scripts/release.py` bumps the version by regex on `VERSION_FILE = ROOT / "token_carbon.py"`.
- `docs/index.html` is a 2,745-line single page with inline `<script>` blocks. The estimator core (from `const A=` to `const S=`) is about 90 KB and 396 lines of JS. Lines 1326–1429 are a generated-constants block between the markers `// >>> BEGIN GENERATED CONSTANTS (scripts/sync_web_constants.py) >>>` and `// <<< END GENERATED CONSTANTS <<<`.
- `scripts/sync_web_constants.py` rewrites that block from `token_carbon`, `router` and `data/*.json`. Its `--check` mode is asserted in `test_calculator_parity.py`.
- `test_calculator_parity.py` already runs a golden-vector parity test:
  - it reads `data/calculator_parity_cases.json` (`_meta.tolerance_rel` plus `cases`);
  - it cuts the JS core out of the HTML, appends a harness and runs it under `node -`;
  - it compares energy and gCO2e low/mid/high, embodied, token split and contract view against `tc.footprint(...)`, with `grid.intensity` and `grid.data_centers` mocked.
- So today's design is "constants generated from one source, formulas written twice, held together by a golden-vector test". Only the formulas are duplicated.

## Q1. Packaging in 2025–2026: backend, layout, entry points, package data, versioning, PyPI, uv tool / pipx

### Takeaway
A `pyproject.toml` with **hatchling**, the version read from the existing `__version__` (regex source), one `[project.scripts]` console entry point, and the datasets moved *inside* the package is the lowest-friction fit for this repo. It keeps `scripts/release.py` working unchanged and builds a pure-Python wheel that both `uv tool install` and Pyodide's `micropip` can install. `uv_build` is a credible lighter option but has fewer escape hatches. Publish with PyPI Trusted Publishing from GitHub Actions.

### Cited Findings
**The Packaging User Guide tutorial lists five backends,** with these exact `[build-system]` pins. The minimum versions are the ones that introduced the new SPDX license metadata. — [PyPA tutorial](https://packaging.python.org/en/latest/tutorials/packaging-projects/)

| Backend | `requires` | `build-backend` |
|---|---|---|
| Hatchling (tutorial default) | `hatchling >= 1.26` | `hatchling.build` |
| setuptools | `setuptools >= 77.0.3` | `setuptools.build_meta` |
| Flit | `flit_core >= 3.12.0, <5` | `flit_core.buildapi` |
| PDM | `pdm-backend >= 2.4.0` | `pdm.backend` |
| uv | `uv_build >= 0.13, <0.14` | `uv_build` |

**Other points from the same tutorial:**
- License metadata is now an SPDX expression, for example `license = "MIT"`, plus `license-files = ["LICEN[CS]E*"]`. — [PyPA tutorial](https://packaging.python.org/en/latest/tutorials/packaging-projects/)
- The tutorial uses a `src/` layout, with the package directory under `src/` named after the distribution with hyphens turned into underscores. — [PyPA tutorial](https://packaging.python.org/en/latest/tutorials/packaging-projects/)
- For CI publishing it recommends "Trusted Publishing instead of storing a long-lived API token". — [PyPA tutorial](https://packaging.python.org/en/latest/tutorials/packaging-projects/)

**uv_build:**
- It is pinned as `requires = ["uv_build>=0.13.15,<0.14"]`. It follows uv's versioning policy, and the docs recommend an upper bound. — [uv build backend docs](https://docs.astral.sh/uv/concepts/build-backend/)
- Layout: by default it expects `src/<package_name>/__init__.py`. A flat layout is allowed with `module-root = ""` and `module-name = "..."`. — [uv build backend docs](https://docs.astral.sh/uv/concepts/build-backend/)
- Limitations: it "currently only supports pure Python code". For build scripts or more flexible layouts the docs point to hatchling. — [uv build backend docs](https://docs.astral.sh/uv/concepts/build-backend/)
- Package data: "Most packages store small data in the module root alongside the source code". Directories listed under `tool.uv.build-backend.data` go into the wheel's `.data`, and "there are no specific wheel includes". The page does not mention dynamic versions. — [uv build backend docs](https://docs.astral.sh/uv/concepts/build-backend/)

**Versioning:**
- Hatch's default version source is a regex. `[tool.hatch.version] path = "..."` finds a `__version__` or `VERSION = "..."` string by default, and a custom `pattern` needs a named group `version`. — [Hatch versioning docs](https://hatch.pypa.io/latest/version/)
- For git-tag versions:
  - hatch-vcs uses `[tool.hatch.version] source = "vcs"` and must be listed in `build-system.requires`. The latest release seen was 0.4.0. Only Git is supported for its metadata hook. — [hatch-vcs on PyPI](https://pypi.org/project/hatch-vcs)
  - setuptools-scm now uses `requires = ["setuptools>=80", "setuptools-scm[simple]>=9.2"]` with `dynamic = ["version"]`. The default tag regex accepts a leading `v`. — [setuptools-scm docs](https://setuptools-scm.readthedocs.io/en/stable/)
  - There is a known footgun when a runtime `__version__` must agree with a VCS-derived version. — [hatch-vcs-footgun-example](https://github.com/maresb/hatch-vcs-footgun-example)

**Trusted Publishing:**
- The GitHub Actions job needs `permissions: id-token: write`, set at job level ("Without it, the publishing action won't have sufficient permissions to identify itself to PyPI"). — [PyPI docs](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
- It uses `uses: pypa/gh-action-pypi-publish@release/v1`. — [PyPI docs](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
- A GitHub environment such as `environment: pypi` is "optional, but strongly encouraged". — [PyPI docs](https://docs.pypi.org/trusted-publishers/using-a-publisher/)

### Inferences
**Recommended config.** This is a sketch. The distribution name `grams-per-token` and the module names are illustrative.
```toml
[build-system]
requires = ["hatchling>=1.26"]
build-backend = "hatchling.build"

[project]
name = "grams-per-token"
dynamic = ["version"]
requires-python = ">=3.10"
license = "MIT"            # match LICENSE; data licences in DATA_LICENSES.md
license-files = ["LICENSE", "DATA_LICENSES.md"]
dependencies = []          # core is stdlib-only today

[project.scripts]
grams-per-token = "grams_per_token.cli:main"   # wraps token_carbon's argparse main

[tool.hatch.version]
path = "src/grams_per_token/__init__.py"       # or token_carbon.py; regex picks up __version__

[tool.hatch.build.targets.wheel]
packages = ["src/grams_per_token"]
```
- **Why hatchling over uv_build:** the regex version source matches `scripts/release.py` (which already rewrites `__version__`). It handles flat-to-src migration and data include/exclude globs flexibly. It is the PyPA tutorial default. uv_build would also work, since the code is pure Python, but its docs don't document a dynamic version from a file. Treat that as unconfirmed rather than absent.
- **Why not git-tag versioning:** `provenance.py` writes `tc.__version__` into every decision-ledger record, and the release bumper edits that string. Switching to hatch-vcs or setuptools-scm would force `importlib.metadata.version()` lookups and create the runtime/VCS mismatch risk shown in the footgun repo. Keep the static `__version__` as the single source.
- **Layout:** move to `src/grams_per_token/` with `data/` *inside* the package. `Path(__file__).parent / "data"` then keeps working in the wheel, and `importlib.resources.files("grams_per_token") / "data"` is the more robust form.
- **Trim the shipped data.** 4.9 MB includes study artefacts such as `swebench_pareto_sample.json.gz`, `mooncake/` traces, `pareto_results.json` and the OpenRouter snapshot. Ship only the runtime tables in the wheel (provider_zones, provider_hardware, annual_intensity, mlenergy/inferencex/mlperf priors, closed_model_sizes, list_prices, google_cfe, training) and keep the research datasets in the repo or sdist only.
- **Other modules:** decide on `router`, `advisor`, `report`, `usage_import` and `grid`. Either make them submodules of one package (simplest) or ship a core estimator package plus an extras-gated CLI. One package with subcommands fits a research tool.
- **Flat modules break isolation.** A flat layout lets tests import the working tree instead of the installed wheel. This is the main reason the PyPA tutorial uses `src/` (the tutorial links to the discussion but does not argue it).
- **Install paths for users:**
  - `uv tool install grams-per-token` or `pipx install grams-per-token` puts the `[project.scripts]` command on PATH in an isolated environment.
  - `uvx grams-per-token ...` runs it ad hoc.
  - These are standard uv/pipx behaviours; not re-fetched in this session.
- **CI:** build with `python -m build` or `uv build`, then publish from a tag-triggered job using Trusted Publishing and `environment: pypi`.

### Gaps
- I did not fetch the uv `tool install` and pipx pages this session. The install-path statements above come from general knowledge of those tools, not from fetched sources.
- Whether `uv_build` supports `dynamic = ["version"]` from a file is not stated on its docs page.
- I did not confirm whether PyPI attestations are produced by default with `gh-action-pypi-publish`; the fetched page did not say.

## Q2. Options for single-source maths across a Python CLI and a static GitHub Pages page

### Takeaway
For this repo, the best trade-off is to **upgrade the existing "generated constants + golden vectors" pattern into a declarative spec.** All coefficients, bands and lookup tables would come from JSON emitted by Python. The remaining roughly 400 lines of JS formulas stay hand-written but are fenced by a larger, auto-generated golden-vector suite.

The only true single-source option that keeps the page static is **running the actual Python core in the browser with Pyodide**. It is now practical because the core is stdlib-only and installs as a pure wheel, but it costs a multi-MB first load. Transpilers, embedded JS engines and Rust/WASM are each worse fits for a small research codebase.

### Cited Findings
**Pyodide (CPython in WASM):**
- Latest stable is served from `https://cdn.jsdelivr.net/pyodide/v314.0.8/full/`. The "full" distribution tarball is "quite large (200+ megabytes)" because it includes all vendored wheels. A "core" variant carries the minimal files. — [Pyodide deploying docs](https://pyodide.org/en/stable/usage/downloading-and-deploying.html)
- Any static host works if it sets the WASM MIME type and CORS headers; GitHub Pages is named as an example. — [Pyodide deploying docs](https://pyodide.org/en/stable/usage/downloading-and-deploying.html)
- "Pure Python wheels can also be installed from any URL with micropip". The URL must end in `.whl` with a PEP 427-valid filename, and the server must send CORS headers. `pyodide.loadPackage()` from a URL does no dependency resolution. — [Pyodide loading packages](https://pyodide.org/en/stable/usage/loading-packages.html)

**Pyodide versus MicroPython download size:**
- PyScript's MicroPython preview page describes Pyodide as "rather large (circa 11Mb)" and "slow to start up", versus MicroPython at 303 KB starting in "a few thousandths of a second (from a warm cache)". — [PyScript MicroPython about](https://pyscript.net/tech-preview/micropython/about.html)
- Current PyScript architecture docs put MicroPython at about 170 KB compressed. — [PyScript architecture docs 2026.1.1](https://docs.pyscript.net/2026.1.1/user-guide/architecture), via search summary
- Other figures vary by date: about 6.5 MB compressed (2022) and 10–20 MB initial download (2024 forum). No controlled recent load-time benchmark was found. — [Simon Willison 2022](https://www.simonwillison.net/2022/Nov/9/pyscript-updates-bytecode-alliance-pyodide-and-micropython), [discuss.python.org](https://discuss.python.org/t/python-in-the-browser/4248/17)
- MicroPython ships "micro" reimplementations of popular libraries, so the stdlib is reduced. — [PyScript MicroPython about](https://pyscript.net/tech-preview/micropython/about.html)

**Embedding JS in Python:**
- PyMiniRacer (V8 in Python) was revived in 2024 and is maintained by Ben Creech as `mini-racer`. 0.13.0 (2025-12-07) upgraded V8 12.6 to 14.3, and 0.14.1 (2026-01-31) fixed a memory leak. It is a compiled V8 wheel. — [mini-racer on PyPI](https://pypi.org/project/mini-racer/)

**Rust/WASM:**
- Ruff is a real project that ships a Rust core to Python, via maturin, and to the browser, via a separate `ruff_wasm` crate built with wasm-pack/wasm-bindgen. Its npm packages are `@astral-sh/ruff-wasm-bundler`, `-web` and `-nodejs`, and the crate is "a WASM version of the Ruff API". — [ruff_wasm README](https://github.com/astral-sh/ruff/tree/main/crates/ruff_wasm)
- maturin builds PyO3 wheels, and PyO3 suggests `crate-type = ["cdylib", "rlib"]` so the core is also usable as a plain Rust library. — [maturin README](https://raw.githubusercontent.com/PyO3/maturin/main/README.md)
- I found no single crate exposing both PyO3 and wasm-bindgen. The pattern seen (Ruff) is one core crate plus thin binding crates. — search summary, [py-rust-fib reference repo](https://github.com/kafonek/py-rust-fib)

### Inferences
**Option-by-option assessment for this repo:**

1. **Declarative spec plus golden vectors (recommended now).** The repo is already 60% of the way there: the constants are generated and the parity harness exists.
   - Next steps:
     - Move every numeric literal and lookup table still inside the JS core into the generated block, or into a `docs/model_spec.json` that the page `fetch`es and Python loads.
     - Restrict hand-written JS to pure functions of the spec.
     - Generate golden cases from Python over a grid of model × provider × hardware × regime × token sizes.
   - Formula definitions as data (an expression DSL) are possible but over-engineered for about 400 lines. A DSL interpreter is itself code that must match in both languages.
   - Costs: no new runtime, page stays instant, no build step. Formulas still exist twice, but drift is caught by CI.
2. **Pyodide running the real `token_carbon` (best true single source).**
   - Feasible because the core is stdlib-only: build the wheel, copy it into `docs/` as a valid `.whl` name, then `micropip.install("./grams_per_token-X-py3-none-any.whl")` from the same origin, so there is no CORS issue.
   - Changes needed: `urllib` network calls (live grid intensity) must be disabled or routed through `pyodide.http` or JS `fetch`, and `data/` must ship inside the wheel.
   - Cost: multi-MB first load (roughly 6–11 MB per the sources above) and around a second or more of cold start (not benchmarked here). The JS UI code stays.
   - Workable pattern: keep the JS maths for instant first paint, lazy-load Pyodide in a worker, and display "verified by reference implementation". Alternatively, make Pyodide the only engine and accept the load.
3. **PyScript with MicroPython (about 170–303 KB).** Small, but not CPython.
   - `dataclasses`, `statistics`, `pathlib` and `urllib` are likely missing or reduced, so the core would need a MicroPython-compatible subset. That is a second dialect, which defeats single-source. Not recommended.
4. **Transpile Python to JS (Transcrypt, Brython).**
   - Brython is a browser-side interpreter, not a true transpiler, with its own runtime size.
   - Transcrypt output semantics differ for float formatting, integer division and dict ordering edge cases, and both projects are niche. Parity tests would still be needed.
   - Not recommended; currency of either project was not checked this session.
5. **JS/TS core called from Python (mini-racer or QuickJS bindings).**
   - Moves the source of truth to JS. The Python CLI would gain a compiled V8 or QuickJS dependency, the research code (calibration, router, validation scripts) would lose direct access to Python internals, and debugging crosses a language boundary.
   - Poor fit for a Python-first research codebase.
6. **Rust core with PyO3/maturin and wasm-bindgen.**
   - Proven at scale (Ruff), but the core would be rewritten in Rust, every wheel would need a native build matrix, and contributor friction would rise.
   - Wildly disproportionate for about 2.5k lines of float arithmetic. Not recommended.
- **Phasing:** do (1) now, and keep (2) as an optional "reference mode" once the package exists. Making the wheel Pyodide-installable is nearly free if network calls are already behind `offline=True` (`token_carbon.py` line 1996 already has an offline path).

### Gaps
- No measured 2026 Pyodide cold-start time or transfer size for the core runtime on a static host. The figures are from PyScript docs, blogs and forums.
- I did not check the current maintenance status of Transcrypt, Brython or QuickJS Python bindings this session.
- I did not check whether GitHub Pages serves `.wasm` with the correct MIME type today. The Pyodide docs name it as a working host, and jsDelivr would serve the runtime regardless.

## Q3. Examples of projects that did this

### Takeaway
None of the obvious carbon-calculator peers found keeps a static JS page in lockstep with a Python library. They either run Python on a server (EcoLogits calculator on Hugging Face Spaces, Green Algorithms on Plotly Dash) or are web-only. The best-documented dual-target example is Ruff (Rust core, maturin plus wasm-bindgen), and the best parity-suite example is the JSON Schema Test Suite.

### Cited Findings
- The EcoLogits calculator is a Hugging Face Space (`genai-impact/ecologits-calculator`) using Gradio with `app.py` as entry point. It calls the EcoLogits Python library (`compute_llm_impacts`) on the server, and earlier snapshots used Streamlit. — [HF Space README](https://huggingface.co/spaces/genai-impact/ecologits-calculator/raw/main/README.md), [app.py](https://huggingface.co/spaces/genai-impact/ecologits-calculator/raw/main/app.py)
- The Green Algorithms calculator is built with Plotly Dash in Python, with reference data in a separate repo's `/data` directory. — [green-algorithms-tool](https://github.com/greenalgorithms/green-algorithms-tool)
- Ruff ships the same Rust core to PyPI and to npm (`@astral-sh/ruff-wasm-*`). — [ruff_wasm](https://github.com/astral-sh/ruff/tree/main/crates/ruff_wasm)

### Inferences
- Server-hosted Python avoids duplication but needs hosting, which is incompatible with a pure GitHub Pages site. Pyodide is the static-site equivalent of what EcoLogits does with Gradio.
- grams-per-token's current approach (generated constants plus golden parity) is already more rigorous than these peers on cross-implementation fidelity.

### Gaps
- I did not verify CodeCarbon's web or dashboard components this session. As far as I know CodeCarbon has no static in-browser re-implementation of its maths, but that is not sourced here.
- I found no confirmed separate pip package for Green Algorithms that shares the web formula.

## Q4. Cross-language parity testing patterns (shared golden vectors)

### Takeaway
Use one language-agnostic JSON vector file that is versioned with the spec. Each implementation consumes it with only a JSON parser, and a CI job runs both and fails on drift. The repo already does this. Its gaps are coverage (hand-picked cases), regeneration discipline and tolerance policy.

### Cited Findings
**The JSON Schema Test Suite is the canonical example:**
- It is a set of JSON test objects that is language-agnostic and "should require only a JSON parser". — [JSON-Schema-Test-Suite](https://github.com/json-schema-org/JSON-Schema-Test-Suite)
- Converting them into tests for a given framework is up to each implementation's author. — [JSON-Schema-Test-Suite](https://github.com/json-schema-org/JSON-Schema-Test-Suite)
- It is consumed as a git submodule or subtree, and `main` is kept stable. — [JSON-Schema-Test-Suite](https://github.com/json-schema-org/JSON-Schema-Test-Suite)
- Its validation suite spans every released spec version. — [JSON-Schema-Test-Suite](https://github.com/json-schema-org/JSON-Schema-Test-Suite)

### Inferences
**Recommended pattern for this repo,** building on `data/calculator_parity_cases.json` and `test_calculator_parity.py`:
- **Generated expected outputs.** Python writes the expected outputs into the vector file (`scripts/gen_parity_vectors.py --check`). Both implementations then assert against stored numbers, rather than JS against live Python. This catches *both* sides regressing together, and gives reviewers a readable diff when the model changes intentionally.
- **Systematic plus edge coverage.** Use a cartesian grid over every `WEB_MODELS` × `WEB_PROVIDERS` entry × hardware tiers × regimes × token-size decades. Add edge cases: zero cached tokens, all-cached, huge outputs, MoE versus dense, and providers with BTM or contracts.
- **Property and fuzz tests.** Add seeded random cases (fixed seed stored in `_meta`) so coverage grows without hand curation.
- **Tolerance policy.**
  - Keep `tolerance_rel` tight, for example 1e-9, because both use IEEE-754 doubles. Note that `Math.pow`/`exp`/`log` can differ from CPython's libm in the last ulp.
  - Compare categorical outputs (tier, method key) exactly.
  - Record any looser tolerance per field in `_meta` with a reason.
- **Version stamp.** Embed `estimator_version` and a hash of the spec constants in the vector file `_meta`. The page can show the same hash, so a reader can confirm the web numbers match a released CLI version. This pairs with the existing provenance ledger.
- **Extract the JS core into its own file.** Move it into `docs/estimator.js` (an ES module imported by `index.html`). Then Node imports it directly instead of slicing `const A=`…`const S=` out of the HTML by string index, which is a fragile coupling that breaks silently if variables are renamed. The page stays static with no build step.
- **Pyodide cross-check (if adopted).** A Playwright or Node test could load the wheel in Pyodide and run the same vectors, proving that the in-browser Python and the CLI agree.

### Gaps
- No cited source was found on libm last-ulp differences between V8 and CPython. The tolerance advice comes from general floating-point knowledge.
