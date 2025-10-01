"""
Job management system for tracking training jobs.
Designed by DevOps Specialist for production-grade job tracking, logging, and state management.

Responsibilities:
- Create and track unique job IDs
- Maintain job metadata (status, timestamps, parameters)
- Persist job state to disk for crash recovery
- Provide thread-safe access to job information
"""

import os
import json
import uuid
import threading
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Literal
from dataclasses import dataclass, asdict, field


JobStatus = Literal["queued", "running", "completed", "failed"]


@dataclass
class JobMetadata:
    """
    Comprehensive metadata for a training job.
    Tracks all relevant information for monitoring and debugging.
    """
    job_id: str
    user_id: str
    status: JobStatus
    created_at: str
    updated_at: str
    output_dir: str
    logs_path: str
    result_dir: str

    # Training parameters (sanitized)
    params: Dict[str, Any] = field(default_factory=dict)

    # Metrics and progress tracking
    metrics: Optional[Dict[str, Any]] = None
    progress: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary for serialization"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobMetadata":
        """Reconstruct metadata from dictionary"""
        return cls(**data)


class JobManager:
    """
    Thread-safe job manager for tracking training jobs.

    Features:
    - Unique job ID generation
    - Persistent state storage (JSON)
    - Thread-safe operations
    - Automatic directory structure creation
    - Crash recovery support

    Architecture:
    - Jobs stored in ./jobs/{job_id}/
    - Metadata persisted to ./jobs/{job_id}/metadata.json
    - Central index maintained in ./jobs/jobs_index.json
    """

    def __init__(self, jobs_base_dir: str = "./jobs"):
        """
        Initialize JobManager with base directory for job storage.

        Args:
            jobs_base_dir: Root directory for all job artifacts
        """
        self.jobs_base_dir = Path(jobs_base_dir)
        self.jobs_base_dir.mkdir(exist_ok=True)

        # Thread-safe job registry
        self._jobs: Dict[str, JobMetadata] = {}
        self._lock = threading.RLock()

        # Index file for job discovery
        self.index_file = self.jobs_base_dir / "jobs_index.json"

        # Load existing jobs from disk (crash recovery)
        self._load_jobs_from_disk()

    def create_job(
        self,
        user_id: str,
        params: Dict[str, Any],
        output_dir: Optional[str] = None
    ) -> JobMetadata:
        """
        Create a new training job with unique ID and directory structure.

        Args:
            user_id: User identifier
            params: Training parameters
            output_dir: Optional custom output directory

        Returns:
            JobMetadata: Initialized job metadata
        """
        with self._lock:
            # Generate unique job ID
            job_id = self._generate_job_id()

            # Create job directory structure
            job_dir = self.jobs_base_dir / job_id
            job_dir.mkdir(exist_ok=True)

            # Determine output directories
            if output_dir is None:
                result_dir = str(job_dir / "results")
            else:
                result_dir = output_dir

            Path(result_dir).mkdir(parents=True, exist_ok=True)

            logs_path = str(job_dir / "training.log")

            # Create job metadata
            now = datetime.utcnow().isoformat() + "Z"
            metadata = JobMetadata(
                job_id=job_id,
                user_id=user_id,
                status="queued",
                created_at=now,
                updated_at=now,
                output_dir=str(job_dir),
                logs_path=logs_path,
                result_dir=result_dir,
                params=self._sanitize_params(params)
            )

            # Register job
            self._jobs[job_id] = metadata

            # Persist to disk
            self._save_job_metadata(metadata)
            self._save_index()

            return metadata

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        error: Optional[str] = None
    ) -> None:
        """
        Update job status with timestamp.

        Args:
            job_id: Job identifier
            status: New status
            error: Optional error message (for failed jobs)
        """
        with self._lock:
            if job_id not in self._jobs:
                raise ValueError(f"Job {job_id} not found")

            metadata = self._jobs[job_id]
            metadata.status = status
            metadata.updated_at = datetime.utcnow().isoformat() + "Z"

            if error:
                metadata.error = error

            # Persist updates
            self._save_job_metadata(metadata)
            self._save_index()

    def update_metrics(
        self,
        job_id: str,
        metrics: Dict[str, Any]
    ) -> None:
        """
        Update job metrics (called during training).

        Args:
            job_id: Job identifier
            metrics: Training metrics dictionary
        """
        with self._lock:
            if job_id not in self._jobs:
                raise ValueError(f"Job {job_id} not found")

            metadata = self._jobs[job_id]
            metadata.metrics = metrics
            metadata.updated_at = datetime.utcnow().isoformat() + "Z"

            self._save_job_metadata(metadata)

    def update_progress(
        self,
        job_id: str,
        progress: Dict[str, Any]
    ) -> None:
        """
        Update job progress (epoch, step counters).

        Args:
            job_id: Job identifier
            progress: Progress information
        """
        with self._lock:
            if job_id not in self._jobs:
                raise ValueError(f"Job {job_id} not found")

            metadata = self._jobs[job_id]
            metadata.progress = progress
            metadata.updated_at = datetime.utcnow().isoformat() + "Z"

            self._save_job_metadata(metadata)

    def get_job(self, job_id: str) -> Optional[JobMetadata]:
        """
        Retrieve job metadata by ID.

        Args:
            job_id: Job identifier

        Returns:
            JobMetadata if found, None otherwise
        """
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, user_id: Optional[str] = None) -> list[JobMetadata]:
        """
        List all jobs, optionally filtered by user.

        Args:
            user_id: Optional user filter

        Returns:
            List of job metadata
        """
        with self._lock:
            jobs = list(self._jobs.values())

            if user_id:
                jobs = [j for j in jobs if j.user_id == user_id]

            # Sort by creation time (newest first)
            jobs.sort(key=lambda j: j.created_at, reverse=True)

            return jobs

    def job_exists(self, job_id: str) -> bool:
        """Check if job exists"""
        with self._lock:
            return job_id in self._jobs

    # Private helper methods

    def _generate_job_id(self) -> str:
        """Generate unique job identifier"""
        return f"job_{uuid.uuid4().hex[:16]}"

    def _sanitize_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize parameters for storage (remove sensitive data if needed).

        Args:
            params: Raw parameters dictionary

        Returns:
            Sanitized parameters
        """
        # Create a copy to avoid mutating original
        sanitized = params.copy()

        # Remove any potentially sensitive keys (add more as needed)
        sensitive_keys = ["api_key", "token", "password", "secret"]
        for key in sensitive_keys:
            if key in sanitized:
                sanitized[key] = "***REDACTED***"

        return sanitized

    def _save_job_metadata(self, metadata: JobMetadata) -> None:
        """Persist job metadata to disk"""
        job_dir = self.jobs_base_dir / metadata.job_id
        metadata_file = job_dir / "metadata.json"

        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, indent=2)

    def _save_index(self) -> None:
        """Persist job index for fast lookup"""
        index = {
            "jobs": {job_id: meta.to_dict() for job_id, meta in self._jobs.items()},
            "last_updated": datetime.utcnow().isoformat() + "Z"
        }

        with open(self.index_file, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)

    def _load_jobs_from_disk(self) -> None:
        """
        Load jobs from disk on startup (crash recovery).
        Scans job directories and reconstructs in-memory state.
        """
        # Try to load from index first (faster)
        if self.index_file.exists():
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    index_data = json.load(f)

                for job_id, job_dict in index_data.get("jobs", {}).items():
                    self._jobs[job_id] = JobMetadata.from_dict(job_dict)

                return
            except Exception as e:
                # If index is corrupted, fall back to scanning directories
                print(f"Warning: Could not load job index ({e}), scanning directories...")

        # Fallback: scan job directories
        if not self.jobs_base_dir.exists():
            return

        for job_dir in self.jobs_base_dir.iterdir():
            if not job_dir.is_dir() or job_dir.name == "jobs_index.json":
                continue

            metadata_file = job_dir / "metadata.json"
            if metadata_file.exists():
                try:
                    with open(metadata_file, "r", encoding="utf-8") as f:
                        job_dict = json.load(f)
                        metadata = JobMetadata.from_dict(job_dict)
                        self._jobs[metadata.job_id] = metadata
                except Exception as e:
                    print(f"Warning: Could not load job {job_dir.name}: {e}")


# Global singleton instance
_job_manager: Optional[JobManager] = None
_manager_lock = threading.Lock()


def get_job_manager() -> JobManager:
    """
    Get global JobManager instance (singleton pattern).
    Thread-safe lazy initialization.

    Returns:
        JobManager: Global job manager instance
    """
    global _job_manager

    if _job_manager is None:
        with _manager_lock:
            if _job_manager is None:
                _job_manager = JobManager()

    return _job_manager
