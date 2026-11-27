from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.integrations.google_tools import GoogleToolsBridge


def test_calendar_invite_converts_tz_encodes_url_and_avoids_overwrite(tmp_path):
    sgt = timezone(timedelta(hours=8))
    start_sgt = datetime(2026, 11, 25, 17, 0, tzinfo=sgt)  # 09:00 UTC

    res1 = GoogleToolsBridge.generate_calendar_invite(
        summary="Interview & Debrief #1",
        start_time=start_sgt,
        duration_minutes=60,
        description="Check Q&A? Bring notes.",
        location="Zoom & Meet",
        output_dir=tmp_path,
    )
    res2 = GoogleToolsBridge.generate_calendar_invite(
        summary="Second Event Same Time",
        start_time=start_sgt,
        output_dir=tmp_path,
    )

    p1, p2 = Path(res1["ics_file_path"]), Path(res2["ics_file_path"])
    assert p1 != p2
    assert p1.exists() and p2.exists()

    ics1 = p1.read_text(encoding="utf-8")
    assert "DTSTART:20261125T090000Z" in ics1
    assert "DTEND:20261125T100000Z" in ics1

    qs = parse_qs(urlparse(res1["google_calendar_url"]).query)
    assert qs["text"] == ["Interview & Debrief #1"]
    assert qs["details"] == ["Check Q&A? Bring notes."]
    assert qs["dates"] == ["20261125T090000Z/20261125T100000Z"]
