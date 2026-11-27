from datetime import date, datetime, timezone
from types import SimpleNamespace as NS

from src.ui import ui_helpers as h

def job(i, y, m, d, status="Applied", deadline=None):
    return NS(id=i, created_at=datetime(y, m, d, tzinfo=timezone.utc), status=NS(value=status), deadline=deadline)

TODAY = date(2026, 11, 18)

def test_group_by_day_newest_first_undated_last():
    jobs = [job("a", 2026, 11, 10), job("b", 2026, 11, 13), job("c", 2026, 11, 13), job("u", 1970, 1, 1)]
    groups = h.group_by_day(jobs)
    assert [g[0] for g in groups] == [date(2026, 11, 13), date(2026, 11, 10), None]
    assert len(groups[0][1]) == 2

def test_applications_per_day_window():
    jobs = [job(str(i), 2026, 11, 13) for i in range(8)] + [job("x", 2026, 10, 1)]
    days = h.applications_per_day(jobs, 30, TODAY)
    assert len(days) == 30 and days[-1][0] == TODAY and days[0][0] == date(2026, 10, 20)
    assert dict(days)[date(2026, 11, 13)] == 8 and sum(c for _, c in days) == 8

def test_stage_counts_and_unknown_goes_to_closed():
    jobs = [job("a", 2026, 11, 1, "Applied"), job("b", 2026, 11, 1, "Final Round"), job("c", 2026, 11, 1, "Ghosted")]
    assert dict(h.stage_counts(jobs)) == {"Saved": 0, "Applied": 1, "In process": 1, "Offer": 0, "Closed": 1}

def test_when_range_and_labels():
    assert h.when_range("Last 7 days", TODAY) == (date(2026, 11, 12), TODAY)
    assert h.when_range("All time", TODAY) is None
    assert h.day_label(TODAY, TODAY).startswith("Today")
    assert h.day_label(date(2026, 11, 13), TODAY) == "Fri 13 Nov"
    assert h.day_label(None, TODAY) == "No application date"

def test_upcoming_items_sorted_and_bounded():
    jobs = [job("a", 2026, 11, 1, deadline=datetime(2026, 11, 25, tzinfo=timezone.utc)),
            job("b", 2026, 11, 1, deadline=datetime(2027, 3, 1, tzinfo=timezone.utc))]
    evts = [NS(job_id="b", action_deadline=datetime(2026, 11, 20, tzinfo=timezone.utc), next_action="Send follow-up", title="t")]
    items = h.upcoming_items(jobs, evts, TODAY)
    assert [i["what"] for i in items] == ["Send follow-up", "Application deadline"]

def test_source_tag():
    assert h.source_tag([{"tool_name": "list_applications"}], []) == ("From your database", "db")
    assert h.source_tag([{"tool_name": "temporal_rag_search"}], [])[1] == "search"
    assert h.source_tag([{"tool_name": "save_job"}], [])[1] == "action"
    assert h.source_tag([], [1])[1] == "search" and h.source_tag([], []) == ("", "")

def test_esc():
    assert h.esc("<b>A&B</b>") == "&lt;b&gt;A&amp;B&lt;/b&gt;"
