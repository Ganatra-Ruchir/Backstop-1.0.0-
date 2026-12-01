"""Read-only public research page: model evidence and markup contract."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "web/index.html").read_text(encoding="utf-8")


def test_evidence_matches_manifest():
    block = re.search(r'<script id="evaluation-data" type="application/json">(.*?)</script>', HTML)
    assert block
    data = json.loads(block.group(1))
    manifest = json.loads(
        (ROOT / "artifacts/models" / data["version"] / "manifest.json").read_text()
    )
    assert data["test"] == manifest["metrics"]["test"]
    assert data["cost"] == manifest["metrics"]["test_cost"]
    assert data["savings"] == manifest["metrics"]["test_savings"]
    assert data["ci"] == manifest["metrics"]["test_average_precision_ci"]
    assert data["features"] == manifest["n_features"]
    assert data["trained"] == manifest["trained_rows"]
    c = data["cost"]
    assert c["true_positives"] + c["false_negatives"] == data["test"]["positives"]
    assert c["true_positives"] + c["false_positives"] == c["alerts"]
    assert abs(c["do_nothing_cost"] - c["total_cost"] - data["savings"]) < 1e-8


def test_public_page_has_no_scoring_or_external_runtime():
    assert not re.search(r"<(?:form|input|textarea|iframe)\b", HTML, flags=re.I)
    assert not re.search(r"<script[^>]*\bsrc=", HTML, flags=re.I)
    assert not re.search(r"\b(?:fetch|XMLHttpRequest|WebSocket)\s*\(", HTML)
    assert "prefers-reduced-motion" in HTML
    assert "no live banking connection" in HTML
    assert "not observed financial recoveries" in HTML


def test_unique_ids_and_local_navigation():
    ids = re.findall(r'\bid="([^"]+)"', HTML)
    assert len(ids) == len(set(ids))
    for anchor in re.findall(r'href="#([^"]+)"', HTML):
        assert anchor in ids


def test_static_deployment_output_contract():
    settings = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert settings["framework"] is None
    assert settings["buildCommand"] == ""
    assert settings["installCommand"] == ""
    assert settings["outputDirectory"] == "web"
    output = ROOT / settings["outputDirectory"]
    assert (output / "index.html").is_file()
    assert not any(p.is_symlink() for p in output.rglob("*"))
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == {
        "index.html", "README.md"
    }, "Review every new public asset before publication"
    assert not (ROOT / "api").exists(), "Unexpected Vercel API source"
    headers = {h["key"]: h["value"] for h in settings["headers"][0]["headers"]}
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["X-Frame-Options"] == "DENY"


def test_http_root_and_public_output_isolation():
    """Local HTTP smoke test of the configured output, not a hosted Vercel test."""
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from urllib.error import HTTPError
    from urllib.request import urlopen

    settings = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    output = ROOT / settings["outputDirectory"]
    handler = partial(SimpleHTTPRequestHandler, directory=str(output))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        origin = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(origin + "/", timeout=5) as response:
                assert response.status == 200
                assert b"Risk Research Studio" in response.read()
            for route in (
                "/artifacts/models/latest.txt",
                "/src/backstop/serving/app.py",
                "/score",
                "/health",
                "/metrics",
                "/docs",
                "/web/index.html",
            ):
                try:
                    with urlopen(origin + route, timeout=5) as response:
                        raise AssertionError(f"Unexpected public route: {route}: {response.status}")
                except HTTPError as error:
                    assert error.code == 404, route
        finally:
            server.shutdown()
            thread.join(timeout=5)
