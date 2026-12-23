"""Database engine and session management."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from database.models import Base


def database_url() -> str:
    """Return the configured SQLite URL."""
    configured = os.getenv("POTHOLE_DATABASE_URL")
    if configured:
        return configured
    root = Path(__file__).resolve().parents[1]
    database_path = root / "data" / "pothole_events.db"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{database_path.as_posix()}"


def create_database_engine():
    """Create an SQLite-compatible SQLAlchemy engine."""
    url = database_url()
    options = {"connect_args": {"check_same_thread": False, "timeout": 30}} if url.startswith("sqlite") else {}
    return create_engine(url, future=True, **options)


engine = create_database_engine()
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    future=True,
)


def initialize_database() -> None:
    """Create tables and add new nullable columns to existing SQLite databases."""
    Base.metadata.create_all(bind=engine)
    if engine.dialect.name != "sqlite":
        return

    inspector = inspect(engine)
    table_additions = {
        "pothole_detections": {
            "session_id": "VARCHAR(36)",
            "object_class": "VARCHAR(50)",
            "bbox_x1": "FLOAT",
            "bbox_y1": "FLOAT",
            "bbox_x2": "FLOAT",
            "bbox_y2": "FLOAT",
            "frame_number": "INTEGER",
            "image_width": "INTEGER",
            "image_height": "INTEGER",
            "original_filename": "VARCHAR(255)",
            "video_timestamp_sec": "FLOAT",
            "recommended_speed_kmh": "INTEGER",
            "original_image_reference": "VARCHAR(500)",
            "annotated_image_reference": "VARCHAR(500)",
            "annotated_video_reference": "VARCHAR(500)",
            "gps_timestamp": "DATETIME",
            "location_verified": "BOOLEAN NOT NULL DEFAULT 0",
            "address_details": "TEXT",
        },
        "complaints": {
            "original_evidence_path": "VARCHAR(500)",
            "reviewed_by": "INTEGER",
            "reviewed_at": "DATETIME",
            "rejection_reason": "TEXT",
            "internal_remarks": "TEXT",
            "public_status_update": "TEXT",
            "priority_score": "INTEGER",
            "priority_breakdown": "TEXT",
            "reported_pothole_count": "INTEGER DEFAULT 1",
            "similar_verified_reports": "INTEGER DEFAULT 0",
            "source_report_id": "VARCHAR(36)",
            "supporting_report_ids": "TEXT DEFAULT '[]'",
            "address_details": "TEXT",
        },
        "notifications": {
            "event_key": "VARCHAR(100)",
            "complaint_title": "VARCHAR(255)",
            "severity": "VARCHAR(20)",
            "priority": "VARCHAR(20)",
            "location": "VARCHAR(255)",
            "submitted_at": "DATETIME",
        },
        "pothole_reports": {
            "user_id": "INTEGER",
            "canonical_report_id": "VARCHAR(36)",
            "address_details": "TEXT",
            "merged_at": "DATETIME",
            "merged_by": "VARCHAR(100)",
        },
        "audit_logs": {
            "report_id": "VARCHAR(36)",
        },
    }
    with engine.begin() as connection:
        for table, additions in table_additions.items():
            existing_columns = {
                column["name"] for column in inspector.get_columns(table)
            }
            missing = {
                name: sql_type
                for name, sql_type in additions.items()
                if name not in existing_columns
            }
            for name, sql_type in missing.items():
                connection.execute(
                    text(f'ALTER TABLE {table} ADD COLUMN "{name}" {sql_type}')
                )
        indexes = {
            "ix_pothole_reports_canonical": ("pothole_reports", "canonical_report_id"),
            "ix_complaints_source_report": ("complaints", "source_report_id"),
            "ix_audit_logs_report": ("audit_logs", "report_id"),
        }
        for index_name, (table, column) in indexes.items():
            connection.execute(
                text(f"CREATE INDEX IF NOT EXISTS {index_name} ON {table} ({column})")
            )


@contextmanager
def database_session() -> Iterator[Session]:
    """Provide a transaction-scoped session and roll back failed writes."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
