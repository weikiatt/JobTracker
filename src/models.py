from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import uuid


class JobStatus(str, Enum):
    SAVED = "Saved"
    APPLIED = "Applied"
    SCREENING = "Screening"
    TECHNICAL_INTERVIEW = "Technical Interview"
    TAKE_HOME = "Take-Home Task"
    FINAL_ROUND = "Final Round"
    OFFER = "Offer"
    REJECTED = "Rejected"
    WITHDRAWN = "Withdrawn"
    GHOSTED = "Ghosted"


class EventType(str, Enum):
    JOB_SAVED = "Job Saved"
    APPLICATION_SUBMITTED = "Application Submitted"
    RECRUITER_REACHOUT = "Recruiter Reachout"
    SCREENING_CALL = "Screening Call"
    TECHNICAL_INTERVIEW = "Technical Interview"
    SYSTEM_DESIGN_INTERVIEW = "System Design Interview"
    BEHAVIORAL_INTERVIEW = "Behavioral Interview"
    TAKE_HOME_ASSIGNMENT = "Take-Home Assignment"
    FINAL_ROUND = "Final Round"
    OFFER_RECEIVED = "Offer Received"
    OFFER_NEGOTIATION = "Offer Negotiation"
    REJECTION = "Rejection Received"
    STATUS_UPDATE = "Status Update"
    FOLLOW_UP_SENT = "Follow-up Sent"
    NOTE_LOGGED = "Note Logged"
    DEADLINE_REMINDER = "Deadline Reminder"


def get_current_utc() -> datetime:
    return datetime.now(timezone.utc)


# Storage stays in UTC. Everything shown to the user is converted to Singapore time.
SG_TZ = ZoneInfo("Asia/Singapore")


def to_sg(dt: datetime) -> datetime:
    """Convert a stored datetime (naive = UTC) to Singapore time."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(SG_TZ)


def fmt_date(dt: Optional[datetime]) -> str:
    """Absolute date in Singapore time, e.g. 10/11/2026 (dd/mm/yyyy)."""
    return to_sg(dt).strftime("%d/%m/%Y") if dt else "—"


def fmt_datetime(dt: Optional[datetime]) -> str:
    """Absolute date and time in Singapore time, e.g. 10/11/2026 09:30 SGT."""
    return f"{to_sg(dt).strftime('%d/%m/%Y %H:%M')} SGT" if dt else "—"


class Job(BaseModel):
    id: str = Field(default_factory=lambda: f"job_{uuid.uuid4().hex[:8]}")
    title: str
    company: str
    location: Optional[str] = "Remote"
    salary_range: Optional[str] = "Not specified"
    job_url: Optional[str] = None
    description: Optional[str] = ""
    skills: List[str] = Field(default_factory=list)
    status: JobStatus = JobStatus.SAVED
    deadline: Optional[datetime] = None
    created_at: datetime = Field(default_factory=get_current_utc)
    updated_at: datetime = Field(default_factory=get_current_utc)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "company": self.company,
            "location": self.location,
            "salary_range": self.salary_range,
            "job_url": self.job_url,
            "description": self.description,
            "skills": ",".join(self.skills) if isinstance(self.skills, list) else self.skills,
            "status": self.status.value if isinstance(self.status, JobStatus) else self.status,
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class TimelineEvent(BaseModel):
    id: str = Field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:8]}")
    job_id: str
    event_time: datetime = Field(default_factory=get_current_utc)
    recorded_at: datetime = Field(default_factory=get_current_utc)
    event_type: EventType = EventType.NOTE_LOGGED
    title: str
    notes: str = ""
    next_action: Optional[str] = None
    action_deadline: Optional[datetime] = None
    sentiment_score: Optional[float] = None  # e.g. 1.0 (poor) to 5.0 (great)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "job_id": self.job_id,
            "event_time": self.event_time.isoformat() if self.event_time else None,
            "recorded_at": self.recorded_at.isoformat() if self.recorded_at else None,
            "event_type": self.event_type.value if isinstance(self.event_type, EventType) else self.event_type,
            "title": self.title,
            "notes": self.notes,
            "next_action": self.next_action,
            "action_deadline": self.action_deadline.isoformat() if self.action_deadline else None,
            "sentiment_score": self.sentiment_score,
        }


class TemporalChunk(BaseModel):
    chunk_id: str
    job_id: str
    company: str
    job_title: str
    event_id: Optional[str] = None
    event_type: Optional[str] = None
    timestamp: datetime
    text: str
    score: float = 0.0
    semantic_score: float = 0.0
    temporal_score: float = 0.0
    relative_time_str: str = ""


class ProfileCategory(str, Enum):
    BIO = "Bio & Contact"
    EXPERIENCE = "Work Experience"
    SKILL = "Skills & Tech Stack"
    EDUCATION = "Education & Certifications"
    PROJECT = "Key Projects"
    PREFERENCE = "Preferences & Goals"
    STAR_STORY = "STAR Stories & Achievements"
    RESUME = "Resume & Background"


class ProfileEntry(BaseModel):
    id: str = Field(default_factory=lambda: f"prof_{uuid.uuid4().hex[:8]}")
    category: ProfileCategory = ProfileCategory.BIO
    title: str
    content: str
    tags: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=get_current_utc)
    updated_at: datetime = Field(default_factory=get_current_utc)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category.value if isinstance(self.category, ProfileCategory) else self.category,
            "title": self.title,
            "content": self.content,
            "tags": ",".join(self.tags) if isinstance(self.tags, list) else self.tags,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


