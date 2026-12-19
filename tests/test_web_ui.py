"""The browser front end (web/index.html + web/static/{css,js}/app) against the real server code.

Three kinds of check:

* contract  - the requests the UI builds (tests/fixtures/web_requests.json, generated from the UI's own
              JS and asserted equal to it by tests/web_js/) are accepted by ``validate_request`` and turn
              into the commands the UI says they will;
* integrity - every file the page and its modules reference exists, and ``/`` really serves the app;
* packaging - everything under web/ is covered by a package-data glob, or ``serve`` 404s after pip install.
"""

from __future__ import annotations

import importlib.util
import json
import re
import socket
import threading
import tomllib
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path, PurePosixPath

import pytest

from hybridock_pep.web import server

REPO = Path(__file__).resolve().parent.parent
WEB = REPO / "src" / "hybridock_pep" / "web"
STATIC = WEB / "static"
APP_JS = STATIC / "js" / "app"
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "web_requests.json").read_text())


def _real(body: dict) -> dict:
    """Swap the fixture's placeholder paths for files that exist on this machine."""
    swaps = {
        "__RECEPTOR__": str(server._example_receptor("pdbs/1YCR_mdm2.pdb")),
        "__OFFTARGET__": str(server._example_receptor("pdbs/1I0Z.pdb")),
        "__PEPTIDE_POSE__": str(server._example_receptor("pdbs/1YCR_peptide.pdb")),
    }

    def walk(node):  # substitute in the parsed structure, never in JSON text (Windows paths contain backslashes)
        if isinstance(node, str):
            for key, value in swaps.items():
                node = node.replace(key, value)
            return node
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(body)


# --------------------------------------------------------------------------- #
#  contract
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", sorted(FIXTURE))
def test_requests_the_ui_builds_are_accepted_by_the_server(name: str) -> None:
    check = server.validate_request(_real(FIXTURE[name]))
    assert check["ok"], check["errors"]
    assert check["command"]


def test_dock_request_becomes_the_expected_command() -> None:
    cmd = server.validate_request(_real(FIXTURE["dock"]))["command"]
    for fragment in ("dock", "--peptide ETFSDLWKLLPE", "--site 25.2 -25.61 -7.97", "--box 30",
                     "--n-samples 25", "--output-dir runs/studio/dock_test"):
        assert fragment in cmd, fragment
    assert "--blind" not in cmd


def test_expert_settings_reach_the_command_line() -> None:
    cmd = server.validate_request(_real(FIXTURE["dock_expert"]))["command"]
    for fragment in ("--refine-topk 3", "--seed 7", "--no-minimize", "--ensemble", "--long-checkpoint-threshold 10"):
        assert fragment in cmd, fragment


def test_blind_request_drops_the_site() -> None:
    cmd = server.validate_request(_real(FIXTURE["dock_blind"]))["command"]
    assert "--blind" in cmd
    assert "--site" not in cmd


def test_compare_and_score_requests_use_the_right_subcommands() -> None:
    compare = server.validate_request(_real(FIXTURE["compare"]))["command"]
    assert " selectivity " in compare and "--offtarget-receptor" in compare
    score = server.validate_request(_real(FIXTURE["crystal"]))["command"]
    assert " crystal-score " in score and "--peptide-pdb" in score


def test_the_ui_field_keys_exist_in_the_terminal_ui() -> None:
    """If a field is renamed in tui.FIELDS the browser would silently send a key nobody reads."""
    known = {f["key"] for f in server.serialize_fields()}
    for name, body in FIXTURE.items():
        assert set(body["values"]) <= known, (name, set(body["values"]) - known)


# --------------------------------------------------------------------------- #
#  integrity
# --------------------------------------------------------------------------- #

@pytest.fixture()
def live_server():
    manager = server.JobManager()
    handler = type("TestHandler", (server.StudioHandler,), {"manager": manager})
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _get(base: str, path: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(base + path, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, "", b""


def test_root_serves_the_new_app_and_the_classic_studio_is_still_reachable(live_server: str) -> None:
    status, _, body = _get(live_server, "/")
    assert status == 200 and b"/static/dist/app.mjs" in body
    status, _, body = _get(live_server, "/static/studio.html")
    assert status == 200 and b"studio.js" in body


def test_every_file_the_page_references_is_served_with_a_usable_type(live_server: str) -> None:
    html = (WEB / "index.html").read_text()
    refs = re.findall(r'(?:href|src)="(/static/[^"]+)"', html)
    assert refs, "index.html references no static files?"
    for ref in refs:
        status, ctype, body = _get(live_server, ref)
        assert status == 200 and body, ref
        if ref.endswith(".mjs"):
            assert "javascript" in ctype, f"{ref} served as {ctype!r}: browsers refuse to run it as a module"


def test_the_bundle_is_up_to_date_with_its_sources() -> None:
    """index.html loads static/dist/*, which scripts/build_web.py generates from the readable sources."""
    spec = importlib.util.spec_from_file_location("build_web", REPO / "scripts" / "build_web.py")
    build_web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_web)
    assert build_web.is_fresh(), "static/dist/ is stale: run `python3 scripts/build_web.py` and commit the result"


def test_every_module_import_resolves() -> None:
    for path in APP_JS.rglob("*.mjs"):
        for spec in re.findall(r"from '(\.{1,2}/[^']+)'", path.read_text()):
            assert (path.parent / spec).resolve().exists(), f"{path.relative_to(STATIC)} imports missing {spec}"


def test_css_font_and_data_references_exist() -> None:
    for css in (STATIC / "css" / "app").glob("*.css"):
        for ref in re.findall(r"url\('?(/static/[^')]+)", css.read_text()):
            assert (WEB / ref.lstrip("/")).exists(), f"{css.name}: {ref}"
    proteins = json.loads((STATIC / "data" / "proteins.json").read_text())
    assert proteins
    for p in proteins:
        assert (STATIC / p["file"]).exists(), p["file"]
        assert set(p["site"]) == {"x", "y", "z"} and p["box"]


def test_the_ui_examples_match_the_servers_validated_examples() -> None:
    """Proteins tagged backendExample take their receptor and site from /api/examples at runtime."""
    ids = {e["id"] for e in server.EXAMPLES}
    proteins = json.loads((STATIC / "data" / "proteins.json").read_text())
    tagged = {p["backendExample"] for p in proteins if p.get("backendExample")}
    assert tagged and tagged <= ids


# --------------------------------------------------------------------------- #
#  the 3D viewer (3Dmol.js is vendored: it must work with no network)
# --------------------------------------------------------------------------- #

VENDOR = STATIC / "vendor"


def test_the_viewer_library_is_vendored_not_fetched_from_a_cdn() -> None:
    """At a science fair there is no Wi-Fi. Nothing the page loads may point off this machine."""
    assert (VENDOR / "3Dmol-min.js").is_file()
    assert (VENDOR / "3Dmol-LICENSE.txt").is_file()
    sources = [p.read_text(encoding="utf-8") for p in APP_JS.rglob("*.mjs")]
    sources.append((WEB / "index.html").read_text(encoding="utf-8"))
    for text in sources:
        for host in ("cdn.jsdelivr.net", "unpkg.com", "3dmol.csb.pitt.edu", "cdnjs"):
            assert host not in text, f"the app must not load {host}"
    viewer = (APP_JS / "stage" / "viewer.mjs").read_text(encoding="utf-8")
    assert "vendor/3Dmol-min.js" in viewer


def test_the_vendored_library_keeps_its_licence_on_the_record() -> None:
    notice = (REPO / "NOTICE.md").read_text(encoding="utf-8")
    assert "3Dmol" in notice and "BSD-3-Clause" in notice
    assert "vendor/3Dmol-min.js" in notice
    assert "BSD-3-Clause" in (VENDOR / "3Dmol-LICENSE.txt").read_text(encoding="utf-8")


def test_the_vendored_library_is_served_as_javascript(live_server: str) -> None:
    status, ctype, body = _get(live_server, "/static/vendor/3Dmol-min.js")
    assert status == 200 and len(body) > 100_000
    assert "javascript" in ctype, f"served as {ctype!r}: the browser would refuse to run it"


def test_the_results_screen_keeps_the_canvas_stage_as_its_fallback() -> None:
    """If 3Dmol or WebGL is unavailable the old stage must still draw the result, so neither may go."""
    results = (APP_JS / "ui" / "results.mjs").read_text(encoding="utf-8")
    assert "mountViewer" in results and "stage.setDockPose" in results
    assert (APP_JS / "stage" / "stage.mjs").is_file()
    viewer = (APP_JS / "stage" / "viewer.mjs").read_text(encoding="utf-8")
    assert "return null" in viewer  # createMolViewer resolves to null instead of throwing


def test_the_viewers_residue_classes_match_the_scorers() -> None:
    """"Colour by residue type" claims to be the scorer's own typing; keep the two tables in step."""
    from hybridock_pep.scoring import interaction_map as im

    js = (APP_JS / "stage" / "viewer.mjs").read_text(encoding="utf-8")

    def js_set(name: str) -> set:
        body = re.search(rf"const {name} = \[(.*?)\]", js, re.S)
        assert body, f"{name} is no longer declared the way this test reads it"
        return set(re.findall(r"'([A-Z]{3})'", body.group(1)))

    assert js_set("POS_RES") == im._POS_RES
    assert js_set("NEG_RES") == im._NEG_RES
    assert js_set("POL_RES") == im._POL_RES
    assert js_set("AROM_RES") == im._AROM_RES


# --------------------------------------------------------------------------- #
#  packaging
# --------------------------------------------------------------------------- #

def test_every_shipped_web_file_is_in_the_wheel() -> None:
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text())
    globs = cfg["tool"]["setuptools"]["package-data"]["hybridock_pep"]
    pkg = WEB.parent
    missing = []
    for f in WEB.rglob("*"):
        # code and docs are not data files
        if not f.is_file() or f.suffix in {".pyc", ".py", ".md"} or "__pycache__" in f.parts:
            continue
        rel = f.relative_to(pkg).as_posix()
        # setuptools globs: `*` never crosses a directory, so compare part by part
        if not any(len(PurePosixPath(g).parts) == len(PurePosixPath(rel).parts) and PurePosixPath(rel).match(g)
                   for g in globs):
            missing.append(rel)
    assert not missing, f"not covered by [tool.setuptools.package-data]: {missing}"


# ---------------------------------------------------------------------------
# the static, demo-only copy (scripts/build_pages.py) that free hosts serve
# ---------------------------------------------------------------------------


def _load_build_pages():
    spec = importlib.util.spec_from_file_location("build_pages", REPO / "scripts" / "build_pages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_static_site_is_self_contained_and_relative(tmp_path):
    """The Pages copy must work under a sub-path: relative URLs only, demo flag set, every file present."""
    out = tmp_path / "site"
    assert _load_build_pages().build(out) == 0
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "window.HYBRIDOCK_STATIC = true" in html
    assert '"/static/' not in html and "'/static/" not in html  # nothing absolute
    for ref in re.findall(r'(?:href|src)="(static/[^"]+)"', html):
        assert (out / ref).is_file(), ref
    assert (out / "static" / "data" / "proteins.json").is_file()
    assert (out / ".nojekyll").is_file()
    css = (out / "static" / "dist" / "app.css").read_text(encoding="utf-8")
    for url in re.findall(r"url\('([^']+)'\)", css):
        assert not url.startswith("/"), f"absolute url in app.css: {url}"
        assert (out / "static" / "dist" / url).resolve().is_file(), url
    # the older studio page is not part of the static site
    assert not (out / "static" / "studio.html").exists()


def test_bundle_hash_ignores_line_endings(tmp_path, monkeypatch):
    """git on Windows checks files out with CRLF; that must not make the committed bundle look stale."""
    spec = importlib.util.spec_from_file_location("build_web", REPO / "scripts" / "build_web.py")
    build_web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_web)
    monkeypatch.setattr(build_web, "STATIC", tmp_path)
    lf, crlf = tmp_path / "a.mjs", tmp_path / "b" / "a.mjs"
    (tmp_path / "b").mkdir()
    lf.write_bytes(b"export const x = 1;\nexport const y = 2;\n")
    crlf.write_bytes(b"export const x = 1;\r\nexport const y = 2;\r\n")
    # same relative name needed for equal digests, so hash each from its own root
    first = build_web.digest([lf])
    monkeypatch.setattr(build_web, "STATIC", tmp_path / "b")
    assert build_web.digest([crlf]) == first


def test_example_structures_are_packaged_not_just_in_the_checkout():
    """`serve`'s examples need their receptor files in the wheel, or a pip install shows no example at all."""
    pkg = REPO / "src" / "hybridock_pep"
    globs = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]["hybridock_pep"]
    assert "data/pdbs/*.pdb" in globs
    for ex in server.EXAMPLES:
        assert (pkg / "data" / ex["receptor"]).is_file(), f"{ex['receptor']} is not under src/hybridock_pep/data/"
    assert (pkg / "data" / "pdbs" / "1YCR_peptide.pdb").is_file()  # the Score example's bound pose
