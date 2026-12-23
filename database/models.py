"""SQLAlchemy models for persisted pothole detections."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for database models."""


class PotholeDetection(Base):
    """A single detection event, optionally associated with GPS."""

    __tablename__ = "pothole_detections"
    __table_args__ = (
        Index("ix_pothole_detections_location", "latitude", "longitude"),
        Index("ix_pothole_detections_timestamp", "timestamp"),
        Index("ix_pothole_detections_source_type", "source_type"),
        Index("ix_pothole_detections_severity", "severity"),
        Index("ix_pothole_detections_session_id", "session_id"),
    )

    detection_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source_type: Mapped[str] = mapped_column(String(30), nullable=False)
    gps_accuracy_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    location_source: Mapped[str] = mapped_column(String(30), nullable=False)
    location_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    road_condition: Mapped[str] = mapped_column(String(20), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="new")
    object_class: Mapped[str | None] = mapped_column(String(50), nullable=True)
    bbox_x1: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_y1: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_x2: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_y2: Mapped[float | None] = mapped_column(Float, nullable=True)
    frame_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    video_timestamp_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    recommended_speed_kmh: Mapped[int | None] = mapped_column(Integer, nullable=True)
    address_details: Mapped[str | None] = mapped_column(Text, nullable=True)
    original_image_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)
    annotated_image_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)
    annotated_video_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)
    complaints: Mapped[list[Complaint]] = relationship(
        "Complaint", back_populates="detection"
    )


class DetectionSession(Base):
    """Session-level summary shared by image, video, and webcam processing."""

    __tablename__ = "detection_sessions"
    __table_args__ = (
        Index("ix_detection_sessions_timestamp", "started_at"),
        Index("ix_detection_sessions_source", "source_type"),
    )

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_type: Mapped[str] = mapped_column(String(30), nullable=False)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    detection_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    minor_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    moderate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    severe_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    road_condition: Mapped[str | None] = mapped_column(String(20), nullable=True)
    risk_level: Mapped[str | None] = mapped_column(String(20), nullable=True)
    recommended_speed_kmh: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")


class User(Base):
    """Application user accounts."""

    __tablename__ = "users"
    __table_args__ = (Index("ix_users_email", "email", unique=True),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    mobile: Mapped[str] = mapped_column(String(20), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    address: Mapped[str | None] = mapped_column(String(500), nullable=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="USER")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=datetime.utcnow
    )
    contribution_points: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    badges: Mapped[str] = mapped_column(String(500), nullable=False, default="[]")
    reports: Mapped[list[PotholeReport]] = relationship(
        "PotholeReport", back_populates="user", cascade="all, delete-orphan"
    )
    notifications: Mapped[list[Notification]] = relationship(
        "Notification", back_populates="recipient"
    )
    complaints: Mapped[list[Complaint]] = relationship(
        "Complaint", back_populates="user"
    )
    audit_logs: Mapped[list[AuditLog]] = relationship(
        "AuditLog", back_populates="admin"
    )


class Notification(Base):
    """Persistent notification record for users and admins."""

    __tablename__ = "notifications"
    __table_args__ = (
        Index("ix_notifications_user", "recipient_user_id"),
        Index("ix_notifications_complaint", "complaint_id"),
        Index("ix_notifications_is_read", "is_read"),
        Index("ix_notifications_event_key", "event_key"),
    )

    notification_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    recipient_user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=False
    )
    complaint_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("complaints.complaint_id"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    notification_type: Mapped[str] = mapped_column(String(30), nullable=False)
    event_key: Mapped[str | None] = mapped_column(String(100), nullable=True)
    complaint_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    severity: Mapped[str | None] = mapped_column(String(20), nullable=True)
    priority: Mapped[str | None] = mapped_column(String(20), nullable=True)
    location: Mapped[str | None] = mapped_column(String(255), nullable=True)
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_read: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=datetime.utcnow
    )
    contribution_points: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    badges: Mapped[str] = mapped_column(String(500), nullable=False, default="[]")
    read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    recipient: Mapped[User] = relationship("User", back_populates="notifications")
    complaint: Mapped[Complaint | None] = relationship(
        "Complaint", back_populates="notifications"
    )


class AuditLog(Base):
    """Record of admin actions for audit purposes."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_timestamp", "timestamp"),
        Index("ix_audit_logs_report", "report_id"),
    )

    log_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    admin_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    action: Mapped[str] = mapped_column(String(255), nullable=False)
    complaint_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    report_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=datetime.utcnow
    )
    details: Mapped[str | None] = mapped_column(Text, nullable=True)

    admin: Mapped[User] = relationship("User", back_populates="audit_logs")


class Complaint(Base):
    """User-submitted complaint linked to a detection event."""

    __tablename__ = "complaints"
    __table_args__ = (
        Index("ix_complaints_user", "user_id"),
        Index("ix_complaints_detection", "detection_id"),
        Index("ix_complaints_status", "status"),
        Index("ix_complaints_source_report", "source_report_id"),
    )

    complaint_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    detection_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("pothole_detections.detection_id"), nullable=True
    )
    session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    road_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    city: Mapped[str | None] = mapped_column(String(100), nullable=True)
    state: Mapped[str | None] = mapped_column(String(100), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_source: Mapped[str] = mapped_column(String(30), nullable=False, default="auto")
    address_details: Mapped[str | None] = mapped_column(Text, nullable=True)
    severity: Mapped[str | None] = mapped_column(String(20), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    evidence_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    original_evidence_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    source_type: Mapped[str | None] = mapped_column(String(30), nullable=True)
    status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="Pending Review"
    )
    reviewed_by: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    internal_remarks: Mapped[str | None] = mapped_column(Text, nullable=True)
    public_status_update: Mapped[str | None] = mapped_column(Text, nullable=True)
    priority: Mapped[str] = mapped_column(String(20), nullable=False, default="Normal")
    priority_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    priority_breakdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    reported_pothole_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    similar_verified_reports: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_candidate_ids: Mapped[str] = mapped_column(String(500), nullable=False, default="[]")
    source_report_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    supporting_report_ids: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    after_repair_image_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    repair_completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    repair_remarks: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=datetime.utcnow
    )
    contribution_points: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    badges: Mapped[str] = mapped_column(String(500), nullable=False, default="[]")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    user: Mapped[User] = relationship("User", back_populates="complaints")
    detection: Mapped[PotholeDetection | None] = relationship(
        "PotholeDetection", back_populates="complaints"
    )
    notifications: Mapped[list[Notification]] = relationship(
        "Notification", back_populates="complaint"
    )


class PotholeReport(Base):
    """A public-submitted report, distinct from an AI detection."""

    __tablename__ = "pothole_reports"
    __table_args__ = (
        Index("ix_pothole_reports_submitted_at", "submitted_at"),
        Index("ix_pothole_reports_status", "status"),
        Index("ix_pothole_reports_severity", "severity"),
        Index("ix_pothole_reports_location", "latitude", "longitude"),
        Index("ix_pothole_reports_canonical", "canonical_report_id"),
    )

    report_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    description: Mapped[str] = mapped_column(String(2000), nullable=False)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_accuracy_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    location_source: Mapped[str] = mapped_column(String(30), nullable=False)
    address_details: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)
    duplicate_candidate_ids: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="Pending")
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=True
    )
    canonical_report_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("pothole_reports.report_id", ondelete="SET NULL"), nullable=True
    )
    merged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    merged_by: Mapped[str | None] = mapped_column(String(100), nullable=True)

    user: Mapped[User | None] = relationship("User", back_populates="reports")
    canonical_report: Mapped[PotholeReport | None] = relationship(
        "PotholeReport",
        remote_side=lambda: [PotholeReport.report_id],
        foreign_keys=[canonical_report_id],
        back_populates="duplicates",
    )
    duplicates: Mapped[list[PotholeReport]] = relationship(
        "PotholeReport",
        foreign_keys=[canonical_report_id],
        back_populates="canonical_report",
    )
