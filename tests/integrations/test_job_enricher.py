"""Unit tests for online job enrichment (URL fetch + Gemini search fallback)."""

import io
from unittest.mock import patch

from src.integrations import job_enricher


class _FakeResp:
    def __init__(self, body: str, ctype: str = "text/html"):
        self._buf = io.BytesIO(body.encode("utf-8"))
        self.headers = {"Content-Type": ctype}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_fetch_url_text_strips_scripts_and_tags():
    html = "<html><head><script>bad()</script><style>x{}</style></head><body><h1>AI Engineer</h1><p>Build RAG pipelines.</p></body></html>"
    with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
        with patch("urllib.request.urlopen", return_value=_FakeResp(html)):
            text = job_enricher.fetch_url_text("https://example.com/job/1")
    assert "AI Engineer" in text
    assert "Build RAG pipelines." in text
    assert "bad()" not in text


def test_fetch_url_text_blocks_private_and_loopback_ips():
    with patch("urllib.request.urlopen") as mock_open:
        assert job_enricher.fetch_url_text("http://127.0.0.1:8080/secret") == ""
        assert job_enricher.fetch_url_text("http://169.254.169.254/latest/meta-data/") == ""
        mock_open.assert_not_called()


def test_enrich_job_falls_back_to_web_search_and_preserves_manual_fields(monkeypatch):
    monkeypatch.setattr(job_enricher, "fetch_url_text", lambda url: "")
    monkeypatch.setattr(
        job_enricher,
        "_extract_with_gemini",
        lambda prompt, use_search=False: {
            "description": "Design and evaluate LLM agent systems.",
            "salary_range": "$200k - $250k",
            "skills": ["Python", "LangGraph", "RAG"],
            "location": "Singapore",
        } if use_search else {},
    )

    # Empty fields get enriched from web_search
    res = job_enricher.enrich_job(company="Acme", title="AI Engineer")
    assert res["source"] == "web_search"
    assert "LLM agent" in res["description"]
    assert res["salary_range"] == "$200k - $250k"
    assert res["skills"] == ["Python", "LangGraph", "RAG"]

    # Manual salary & skills are never overwritten
    res2 = job_enricher.enrich_job(
        company="Acme",
        title="AI Engineer",
        existing_salary="SGD 190k",
        existing_skills=["PyTorch"],
    )
    assert res2["salary_range"] == "SGD 190k"
    assert res2["skills"] == ["PyTorch"]
    assert "LLM agent" in res2["description"]


def test_fetch_mycareersfuture_job_parses_v2_json(monkeypatch):
    monkeypatch.setattr(job_enricher, "_extract_with_gemini", lambda *a, **k: {})
    monkeypatch.setattr(job_enricher, "_extract_with_anthropic", lambda *a, **k: {})
    payload = (
        '{"description": "<p>Build LLM agents</p>",'
        '"otherRequirements": "<p>Python 3+ years</p>",'
        '"salary": {"minimum": 6300, "maximum": 8000, "type": {"salaryType": "Monthly"}},'
        '"skills": [{"skill": "Python"}, {"skill": "LangGraph"}]}'
    )
    with patch("urllib.request.urlopen", return_value=_FakeResp(payload, ctype="application/json")):
        res = job_enricher.enrich_job(
            company="Garena",
            title="AI Engineer",
            job_url="https://www.mycareersfuture.gov.sg/job/engineering/ai-engineer-garena-online-1d1ced5f04edeca922a9556ed288e997?source=MCF",
        )
    assert res["source"] == "mycareersfuture_api"
    assert "## Job Description\nBuild LLM agents" in res["description"]
    assert "## Requirements\nPython 3+ years" in res["description"]
    assert res["salary_range"] == "SGD 6,300 - 8,000 Monthly"
    assert res["skills"] == ["Python", "LangGraph"]


def test_extract_skills_with_ai_merges_without_duplicates(monkeypatch):
    monkeypatch.setattr(
        job_enricher,
        "_extract_with_gemini",
        lambda prompt, use_search=False: {"skills": ["Python", "FastAPI", "Docker", "RAG"]},
    )
    merged = job_enricher.extract_skills_with_ai(
        "Build Python + FastAPI services with Docker and RAG.",
        existing=["Python", "LangGraph"],
    )
    assert merged == ["Python", "LangGraph", "FastAPI", "Docker", "RAG"]


def test_format_structured_jd_separates_sections():
    formatted = job_enricher._format_structured_jd({
        "overview": "Build AI systems.",
        "responsibilities": ["Design RAG", "Evaluate agents"],
        "requirements": ["Python", "SQL"],
    })
    assert "## Job Description\nBuild AI systems." in formatted
    assert "## Responsibilities\n- Design RAG\n- Evaluate agents" in formatted
    assert "## Requirements\n- Python\n- SQL" in formatted
