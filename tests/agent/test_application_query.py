import json
from datetime import datetime, timezone

import pytest

from src.agent import application_query as aq
from src.storage.database import Database
from src.models import Job, JobStatus


@pytest.fixture
def db(tmp_path):
    d = Database(db_path=tmp_path / "q.db")

    def add(company, title, day, status=JobStatus.APPLIED):
        d.save_job(Job(title=title, company=company, status=status,
                       created_at=datetime(2026, 11, day, tzinfo=timezone.utc)))

    add("Razer", "AI Software Engineer", 13)
    add("Fuku", "AI Engineer", 13)
    add("6Estates", "Data Scientist", 13, JobStatus.SCREENING)
    add("Octen AI", "AI Engineer", 10)
    add("Western Digital", "Data Scientist", 2, JobStatus.REJECTED)
    return d


def names(result):
    return sorted(j.company for j in result.jobs)


def test_single_day_filter(db):
    r = aq.query_applications(db, date_from="2026-11-13", date_to="2026-11-13")
    assert r.error is None
    assert names(r) == ["6Estates", "Fuku", "Razer"]


def test_date_range_is_inclusive(db):
    r = aq.query_applications(db, date_from="2026-11-10", date_to="2026-11-13")
    assert len(r.jobs) == 4


def test_open_ended_ranges(db):
    assert len(aq.query_applications(db, date_from="2026-11-10").jobs) == 4
    assert names(aq.query_applications(db, date_to="2026-11-02")) == ["Western Digital"]


def test_filters_combine(db):
    r = aq.query_applications(db, date_from="2026-11-13", date_to="2026-11-13", status="screening")
    assert names(r) == ["6Estates"]
    r = aq.query_applications(db, title="data scientist", status="Applied")
    assert r.jobs == []


def test_company_and_title_filters(db):
    assert names(aq.query_applications(db, company="razer")) == ["Razer"]
    assert names(aq.query_applications(db, title="AI Engineer")) == ["Fuku", "Octen AI"]


def test_sort_and_limit(db):
    newest = aq.query_applications(db, limit=2)
    assert all(j.created_at.day == 13 for j in newest.jobs) and len(newest.jobs) == 2
    oldest = aq.query_applications(db, sort="oldest", limit=1)
    assert oldest.jobs[0].company == "Western Digital"


def test_limit_applies_after_date_filter(db):
    r = aq.query_applications(db, date_from="2026-11-13", date_to="2026-11-13", limit=2)
    assert len(r.jobs) == 2


def test_undated_jobs_sort_last_when_oldest_first(db):
    db.save_job(Job(title="X", company="Undated Co",
                    created_at=datetime(1970, 1, 1, tzinfo=timezone.utc)))
    r = aq.query_applications(db, sort="oldest")
    assert r.jobs[-1].company == "Undated Co"
    assert r.jobs[0].company == "Western Digital"


def test_singapore_date_not_utc_date(tmp_path):
    # 17:00 UTC on 12 Nov is 01:00 on 13 Nov in Singapore, so it counts as 13 Nov
    d = Database(db_path=tmp_path / "tz.db")
    d.save_job(Job(title="T", company="Late", created_at=datetime(2026, 11, 12, 17, 0, tzinfo=timezone.utc)))
    assert names(aq.query_applications(d, date_from="2026-11-13", date_to="2026-11-13")) == ["Late"]
    assert aq.query_applications(d, date_from="2026-11-12", date_to="2026-11-12").jobs == []


@pytest.mark.parametrize("kwargs, fragment", [
    ({"status": "Interviewing"}, "Unknown status"),
    ({"date_from": "13 Nov 2026"}, "not a valid date"),
    ({"date_to": "2026-13-45"}, "not a valid date"),
    ({"date_from": "2026-11-20", "date_to": "2026-11-10"}, "after date_to"),
    ({"sort": "random"}, "Unknown sort"),
    ({"limit": "ten"}, "whole number"),
])
def test_bad_input_is_an_error_not_everything(db, kwargs, fragment):
    r = aq.query_applications(db, **kwargs)
    assert fragment in (r.error or "")
    assert r.jobs == []


def test_json_output(db):
    out = json.loads(aq.to_json(aq.query_applications(db, date_from="2026-11-13", date_to="2026-11-13")))
    assert out["source"] == "database" and out["count"] == 3
    assert {j["applied_date"] for j in out["jobs"]} == {"2026-11-13"}
    err = json.loads(aq.to_json(aq.query_applications(db, status="nope")))
    assert err["status"] == "error" and "Applied" in err["valid_statuses"]


def test_markdown_output(db):
    md = aq.to_markdown(aq.query_applications(db, date_from="2026-11-13", date_to="2026-11-13"))
    assert "Found 3 job application(s)" in md and "**Razer**" in md and "13/11/2026" in md
    assert "No jobs found" in aq.to_markdown(aq.query_applications(db, company="nonexistent"))
    assert aq.to_markdown(aq.query_applications(db, status="x")).startswith("Error:")
    assert "oldest first" in aq.to_markdown(aq.query_applications(db, sort="oldest"))
