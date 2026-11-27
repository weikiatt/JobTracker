import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional
from pathlib import Path
from urllib.parse import urlencode

from src.config import Config


class GoogleToolsBridge:
    """
    Calendar helpers: builds a Google Calendar link and an .ics file for an interview or deadline.
    """

    @staticmethod
    def generate_calendar_invite(
        summary: str,
        start_time: datetime,
        duration_minutes: int = 60,
        description: str = "",
        location: str = "Google Meet / Remote",
        output_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Generate a Google Calendar compatible .ics file and standard event payload
        for interviews, technical tests, or follow-up deadlines.
        """
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)
        start_utc = start_time.astimezone(timezone.utc)
        end_utc = start_utc + timedelta(minutes=duration_minutes)
        now = datetime.now(timezone.utc)
        suffix = uuid.uuid4().hex[:6]

        # Format for iCalendar (RFC 5545)
        dt_stamp = now.strftime("%Y%m%dT%H%M%SZ")
        dt_start = start_utc.strftime("%Y%m%dT%H%M%SZ")
        dt_end = end_utc.strftime("%Y%m%dT%H%M%SZ")
        uid = f"job-agent-{int(now.timestamp())}-{suffix}@personal-agent"

        ics_content = f"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//JobApplicationAgent//PersonalAgent//EN
CALSCALE:GREGORIAN
METHOD:REQUEST
BEGIN:VEVENT
UID:{uid}
DTSTAMP:{dt_stamp}
DTSTART:{dt_start}
DTEND:{dt_end}
SUMMARY:{summary}
DESCRIPTION:{description}
LOCATION:{location}
STATUS:CONFIRMED
BEGIN:VALARM
TRIGGER:-PT15M
ACTION:DISPLAY
DESCRIPTION:Reminder for {summary}
END:VALARM
END:VEVENT
END:VCALENDAR"""

        target_dir = output_dir or (Config.BASE_DIR / "data" / "calendar_events")
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / f"event_{int(start_utc.timestamp())}_{suffix}.ics"

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(ics_content.strip())

        params = urlencode({
            "action": "TEMPLATE",
            "text": summary,
            "dates": f"{dt_start}/{dt_end}",
            "details": description,
            "location": location,
        })

        return {
            "status": "success",
            "summary": summary,
            "start_time": start_utc.isoformat(),
            "end_time": end_utc.isoformat(),
            "location": location,
            "ics_file_path": str(file_path),
            "google_calendar_url": f"https://calendar.google.com/calendar/render?{params}",
        }
