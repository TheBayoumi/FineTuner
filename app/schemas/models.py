"""
Pydantic schemas for model download endpoint.
Designed by API Specialist for flexible model distribution.
"""

from typing import Optional, Literal, Dict, Any
from pydantic import BaseModel, Field


class ModelDownloadResponse(BaseModel):
    """
    Response schema for model download endpoint.
    Supports both local file downloads and Hugging Face Hub URLs.
    """
    job_id: str = Field(..., description="Job identifier")
    download_type: Literal["file", "huggingface_url"] = Field(
        ...,
        description="Type of download: direct file or HF Hub URL"
    )
    download_url: Optional[str] = Field(
        None,
        description="Hugging Face Hub repository URL (if applicable)"
    )
    file_path: Optional[str] = Field(
        None,
        description="Local file path for download (if applicable)"
    )
    file_size_mb: Optional[float] = Field(
        None,
        description="Size of the model archive in megabytes"
    )
    model_name: str = Field(..., description="Original base model name")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional model metadata"
    )
    message: str = Field(..., description="Human-readable message")

    class Config:
        schema_extra = {
            "example": {
                "job_id": "job_abc123def456",
                "download_type": "file",
                "download_url": None,
                "file_path": "./jobs/job_abc123def456/model.tar.gz",
                "file_size_mb": 438.2,
                "model_name": "bert-base-uncased",
                "metadata": {
                    "num_labels": 3,
                    "fine_tuned_on": "custom_dataset",
                    "training_date": "2025-10-01"
                },
                "message": "Model archive ready for download"
            }
        }


class ModelUploadConfig(BaseModel):
    """
    Configuration for uploading models to Hugging Face Hub.
    Used internally for model distribution.
    """
    repo_id: str = Field(..., description="Hugging Face repository ID (username/repo-name)")
    private: bool = Field(True, description="Whether the repository should be private")
    token: Optional[str] = Field(None, description="Hugging Face API token (if not in env)")
    commit_message: Optional[str] = Field(
        "Upload fine-tuned model",
        description="Commit message for the upload"
    )

    class Config:
        schema_extra = {
            "example": {
                "repo_id": "myusername/fine-tuned-bert",
                "private": True,
                "token": "hf_xxxxxxxxxx",
                "commit_message": "Upload fine-tuned BERT model for classification"
            }
        }
