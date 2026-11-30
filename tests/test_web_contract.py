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
