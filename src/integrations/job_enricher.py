"""Online job enrichment: fetches job_url or searches the web via Gemini Google Search grounding."""

import ipaddress
import json
import logging
import re
import socket
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

from src.config import Config, PLACEHOLDER_KEYS

logger = logging.getLogger(__name__)

_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
_MAX_PAGE_CHARS = 8000


def extract_skills_with_ai(text: str, existing: Optional[List[str]] = None) -> List[str]:
    """Use the active AI model to extract skills from JD/title text and merge with `existing`."""
    merged = list(existing or [])
    if not (text or "").strip():
        return merged
    prompt = (
        'Extract all required and preferred technical skills, tools, languages, and frameworks from this job text.\n'
        'Return ONLY valid JSON: {"skills": ["<skill1>", "<skill2>"]}.\n\n'
        f"TEXT:\n{text[:_MAX_PAGE_CHARS]}"
    )
    extracted = _extract_with_gemini(prompt, use_search=False) or _extract_with_anthropic(prompt)
    raw = extracted.get("skills") or []
    if isinstance(raw, str):
        raw = [s.strip() for s in raw.split(",") if s.strip()]
    seen = {s.strip().lower() for s in merged if s.strip()}
    for item in raw:
        s = str(item).strip()
        if s and s.lower() not in seen:
            merged.append(s)
            seen.add(s.lower())
    return merged[:25]


class _TextExtractor(HTMLParser):
    """Strip HTML tags, scripts, and styles into plain text (optionally keeping paragraphs/bullets)."""

    def __init__(self, preserve_blocks: bool = False):
        super().__init__()
        self._skip = False
        self._preserve = preserve_blocks
        self._parts: List[str] = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip = True
        elif self._preserve and not self._skip:
            if t in ("p", "div", "br", "h1", "h2", "h3", "h4", "ul", "ol"):
                self._parts.append("\n\n")
            elif t == "li":
                self._parts.append("\n- ")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip = False
        elif self._preserve and not self._skip and t in ("p", "h1", "h2", "h3", "h4", "ul", "ol"):
            self._parts.append("\n\n")

    def handle_data(self, data):
        if not self._skip:
            text = re.sub(r"\s+", " ", data).strip()
            if text:
                if self._preserve and self._parts and not self._parts[-1].endswith(("\n", "- ")):
                    self._parts.append(" ")
                self._parts.append(text)

    def get_text(self) -> str:
        raw = "".join(self._parts) if self._preserve else " ".join(self._parts)
        if self._preserve:
            raw = re.sub(r"[ \t]+\n", "\n", raw)
            raw = re.sub(r"-\s*\n+", "- ", raw)
            return re.sub(r"\n{3,}", "\n\n", raw).strip()
        return raw


def _is_safe_public_url(url: str) -> bool:
    """Reject non-http(s) URLs and loopback/private/link-local targets (SSRF guard)."""
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        host = parsed.hostname.strip().lower()
        if host in ("localhost", "127.0.0.1", "::1"):
            return False
        for info in socket.getaddrinfo(host, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
                return False
        return True
    except Exception:
        return False


def fetch_url_text(url: str, timeout_s: int = 8) -> str:
    """Fetch a public job posting URL and return stripped plain text, or '' on failure."""
    if not _is_safe_public_url(url):
        return ""
    try:
        req = urllib.request.Request(url.strip(), headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if "text/html" not in ctype and "text/plain" not in ctype:
                return ""
            raw = resp.read(250_000).decode("utf-8", errors="ignore")
        parser = _TextExtractor()
        parser.feed(raw)
        return re.sub(r"\s+", " ", parser.get_text()).strip()[:_MAX_PAGE_CHARS]
    except Exception as e:
        logger.debug("fetch_url_text failed for %s: %s", url, e)
        return ""


def _strip_html(html_text: str) -> str:
    parser = _TextExtractor(preserve_blocks=True)
    parser.feed(html_text or "")
    return parser.get_text()


def fetch_mycareersfuture_job(url: str, timeout_s: int = 8) -> Dict[str, Any]:
    """Fetch structured job details from MyCareersFuture's public v2 JSON API."""
    if not url:
        return {}
    m = re.search(r"mycareersfuture\.gov\.sg/.+?-([0-9a-f]{32})(?:[/?#]|$)", url, re.I)
    if not m:
        return {}
    api_url = f"https://api.mycareersfuture.gov.sg/v2/jobs/{m.group(1)}"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as e:
        logger.debug("fetch_mycareersfuture_job failed for %s: %s", url, e)
        return {}

    desc_parts = []
    main_desc = _strip_html(data.get("description") or "")
    if main_desc:
        desc_parts.append(f"## Job Description\n{main_desc}")
    if data.get("otherRequirements"):
        reqs = _strip_html(data["otherRequirements"])
        if reqs:
            desc_parts.append(f"## Requirements\n{reqs}")
    description = "\n\n".join(desc_parts)[:_MAX_PAGE_CHARS]

    sal = data.get("salary") or {}
    s_min, s_max = sal.get("minimum"), sal.get("maximum")
    s_type = (sal.get("type") or {}).get("salaryType", "")
    if s_min and s_max:
        salary_range = f"SGD {int(s_min):,} - {int(s_max):,} {s_type}".strip()
    elif s_min or s_max:
        salary_range = f"SGD {int(s_min or s_max):,} {s_type}".strip()
    else:
        salary_range = "Not specified"

    skills = [
        str(s.get("skill")).strip()
        for s in (data.get("skills") or [])
        if isinstance(s, dict) and s.get("skill")
    ][:15]
    skills = extract_skills_with_ai(description, skills)

    return {
        "description": description,
        "salary_range": salary_range,
        "skills": skills,
        "location": "Singapore",
        "source": "mycareersfuture_api",
    }


def _parse_json_payload(raw_text: str) -> Dict[str, Any]:
    """Extract a JSON object from an LLM reply (handles ```json fences)."""
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _extract_with_gemini(prompt: str, use_search: bool = False) -> Dict[str, Any]:
    provider, key = Config.get_provider_and_key()
    key = key if provider == "gemini" else Config.GEMINI_API_KEY
    if not key or not Config.is_gemini_key_valid():
        return {}
    try:
        from google import genai
        client = genai.Client(api_key=key)
        kwargs: Dict[str, Any] = {"model": Config.GEMINI_MODEL, "contents": prompt}
        if use_search:
            kwargs["config"] = {"tools": [{"google_search": {}}]}
        resp = client.models.generate_content(**kwargs)
        return _parse_json_payload(getattr(resp, "text", "") or "")
    except Exception as e:
        logger.debug("Gemini job enrichment failed (use_search=%s): %s", use_search, e)
        return {}


def _extract_with_anthropic(prompt: str) -> Dict[str, Any]:
    provider, key = Config.get_provider_and_key()
    key = key if provider == "anthropic" else Config.ANTHROPIC_API_KEY
    if not key or key in PLACEHOLDER_KEYS:
        return {}
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        resp = client.messages.create(
            model=Config.ANTHROPIC_MODEL,
            max_tokens=900,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        return _parse_json_payload(text)
    except Exception as e:
        logger.debug("Anthropic job enrichment failed: %s", e)
        return {}


def _format_structured_jd(extracted: Dict[str, Any]) -> str:
    """Format overview, responsibilities, and requirements into a separated full JD."""
    sections: List[str] = []
    overview = str(extracted.get("overview") or extracted.get("description") or "").strip()
    if overview:
        sections.append(f"## Job Description\n{overview}")

    for key, heading in [("responsibilities", "Responsibilities"), ("requirements", "Requirements")]:
        items = extracted.get(key) or []
        if isinstance(items, str):
            items = [line.strip("-• ").strip() for line in items.splitlines() if line.strip()]
        bullets = [f"- {str(x).strip()}" for x in items if str(x).strip()]
        if bullets:
            sections.append(f"## {heading}\n" + "\n".join(bullets))

    return "\n\n".join(sections).strip()


def enrich_job(
    company: str,
    title: str,
    location: str = "",
    job_url: str = "",
    existing_description: str = "",
    existing_salary: str = "",
    existing_skills: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Look up missing job details (description, salary_range, skills, location) from
    `job_url` or Gemini Google Search grounding. Never overwrites existing user values.
    """
    existing_skills = list(existing_skills or [])
    has_desc = bool((existing_description or "").strip())
    has_sal = bool((existing_salary or "").strip()) and existing_salary.strip().lower() != "not specified"
    if has_desc and has_sal and existing_skills:
        return {
            "description": existing_description,
            "salary_range": existing_salary,
            "skills": existing_skills,
            "location": location,
            "source": "existing",
        }

    mcf = fetch_mycareersfuture_job(job_url) if job_url else {}
    if mcf and (mcf.get("description") or mcf.get("skills")):
        return {
            "description": existing_description if has_desc else mcf["description"],
            "salary_range": existing_salary if has_sal else mcf["salary_range"],
            "skills": existing_skills if existing_skills else mcf["skills"],
            "location": location.strip() if location and location.strip() else mcf["location"],
            "source": "mycareersfuture_api",
        }

    page_text = fetch_url_text(job_url) if job_url else ""
    source = "none"
    extracted: Dict[str, Any] = {}

    schema_hint = (
        'Return ONLY valid JSON with keys: '
        '{"overview": "<full role overview / about the role, do not truncate>", '
        '"responsibilities": ["<full responsibility 1>", "<full responsibility 2>"], '
        '"requirements": ["<full requirement / qualification 1>", "<full requirement 2>"], '
        '"salary_range": "<salary range or Not specified>", '
        '"skills": ["<skill1>", "<skill2>"], '
        '"location": "<city/country or Remote>"}. '
        'Include ALL details from the posting; do NOT summarize into a short paragraph.'
    )

    if len(page_text) >= 200:
        prompt = (
            f"Extract structured job details for {title} at {company} from this posting text.\n"
            f"{schema_hint}\n\nTEXT:\n{page_text}"
        )
        extracted = _extract_with_gemini(prompt, use_search=False) or _extract_with_anthropic(prompt)
        if extracted:
            source = "url"

    if not extracted:
        search_prompt = (
            f"Search online for the job posting: '{title}' at '{company}'"
            f"{f' in {location}' if location else ''}.\n"
            f"Find the real job description, salary range (if listed), required technical skills, and location.\n"
            f"{schema_hint}"
        )
        extracted = _extract_with_gemini(search_prompt, use_search=True)
        if extracted:
            source = "web_search"

    raw_skills = extracted.get("skills") or []
    if isinstance(raw_skills, str):
        raw_skills = [s.strip() for s in raw_skills.split(",") if s.strip()]
    clean_skills = [str(s).strip() for s in raw_skills if str(s).strip()][:25]
    formatted_desc = _format_structured_jd(extracted) if extracted else ""

    return {
        "description": existing_description if has_desc else formatted_desc,
        "salary_range": existing_salary if has_sal else (str(extracted.get("salary_range") or "").strip() or "Not specified"),
        "skills": existing_skills if existing_skills else clean_skills,
        "location": location.strip() if location and location.strip() else str(extracted.get("location") or "").strip(),
        "source": source,
    }
