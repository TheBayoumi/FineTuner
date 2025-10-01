"""
Model download API endpoint.
Designed by API Specialist for flexible model distribution.

Endpoints:
- GET /models/{job_id}/download: Download or access fine-tuned models
"""

import os
import logging
import tarfile
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, status, Query
from fastapi.responses import FileResponse

from app.schemas.models import ModelDownloadResponse
from app.core.job_manager import get_job_manager


# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/models", tags=["Models"])


@router.get(
    "/{job_id}/download",
    response_model=ModelDownloadResponse,
    summary="Download fine-tuned model",
    description="""
    Access fine-tuned model artifacts.

    **Local mode**: Returns model archive (tar.gz) for direct download.

    **Hugging Face mode**: Pushes model to HF Hub and returns repository URL.
    Use `?hf_repo_id=username/repo-name&hf_token=xxx` for HF upload.

    The response includes metadata about the model and download location.
    To actually download the file, use the `file_path` from the response.
    """
)
async def download_model(
    job_id: str,
    hf_repo_id: Optional[str] = Query(
        None,
        description="Hugging Face repo ID (e.g., 'username/model-name') for upload"
    ),
    hf_token: Optional[str] = Query(
        None,
        description="Hugging Face API token for authentication"
    )
) -> ModelDownloadResponse:
    """
    Download or access fine-tuned model.

    Args:
        job_id: Training job identifier
        hf_repo_id: Optional HF repository ID for upload
        hf_token: Optional HF API token

    Returns:
        ModelDownloadResponse: Download information

    Raises:
        HTTPException 404: Job or model not found
        HTTPException 400: Invalid request
        HTTPException 500: Internal server error
    """
    try:
        # Get JobManager instance
        job_manager = get_job_manager()

        # Retrieve job metadata
        job_metadata = job_manager.get_job(job_id)

        if not job_metadata:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job {job_id} not found"
            )

        # Check job status
        if job_metadata.status != "completed":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Job {job_id} is not completed (status: {job_metadata.status}). "
                       "Only completed jobs can be downloaded."
            )

        # Check if model directory exists
        model_dir = Path(job_metadata.result_dir)
        if not model_dir.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model directory not found: {model_dir}"
            )

        # If HF repo ID provided, upload to Hugging Face Hub
        if hf_repo_id:
            return await _upload_to_huggingface(
                job_id=job_id,
                model_dir=model_dir,
                repo_id=hf_repo_id,
                token=hf_token,
                model_name=job_metadata.params.get("model_name", "unknown"),
                job_metadata=job_metadata
            )

        # Otherwise, create local archive
        return await _create_local_archive(
            job_id=job_id,
            model_dir=model_dir,
            job_metadata=job_metadata
        )

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        # Internal errors
        logger.error(f"Failed to process model download: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process model download: {str(e)}"
        )


async def _create_local_archive(
    job_id: str,
    model_dir: Path,
    job_metadata
) -> ModelDownloadResponse:
    """
    Create tar.gz archive of model for local download.

    Args:
        job_id: Job identifier
        model_dir: Path to model directory
        job_metadata: Job metadata

    Returns:
        ModelDownloadResponse with local file path
    """
    try:
        # Create archive in job directory
        archive_path = model_dir.parent / f"{job_id}_model.tar.gz"

        logger.info(f"Creating model archive: {archive_path}")

        # Create tar.gz archive
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(model_dir, arcname=os.path.basename(model_dir))

        # Calculate file size
        file_size_mb = archive_path.stat().st_size / (1024 * 1024)

        return ModelDownloadResponse(
            job_id=job_id,
            download_type="file",
            download_url=None,
            file_path=str(archive_path),
            file_size_mb=round(file_size_mb, 2),
            model_name=job_metadata.params.get("model_name", "unknown"),
            metadata={
                "num_labels": job_metadata.params.get("num_labels"),
                "training_date": job_metadata.created_at,
                "metrics": job_metadata.metrics
            },
            message=f"Model archive created successfully at {archive_path}"
        )

    except Exception as e:
        raise Exception(f"Failed to create archive: {str(e)}")


async def _upload_to_huggingface(
    job_id: str,
    model_dir: Path,
    repo_id: str,
    token: Optional[str],
    model_name: str,
    job_metadata
) -> ModelDownloadResponse:
    """
    Upload model to Hugging Face Hub.

    Args:
        job_id: Job identifier
        model_dir: Path to model directory
        repo_id: HF repository ID
        token: HF API token
        model_name: Base model name
        job_metadata: Job metadata

    Returns:
        ModelDownloadResponse with HF Hub URL
    """
    try:
        from huggingface_hub import HfApi, create_repo

        # Initialize HF API
        api = HfApi(token=token)

        logger.info(f"Uploading model to Hugging Face Hub: {repo_id}")

        # Create repository if it doesn't exist
        try:
            create_repo(
                repo_id=repo_id,
                token=token,
                private=True,
                exist_ok=True
            )
        except Exception as e:
            logger.warning(f"Could not create repo (may already exist): {e}")

        # Upload model files
        api.upload_folder(
            folder_path=str(model_dir),
            repo_id=repo_id,
            token=token,
            commit_message=f"Upload fine-tuned model from job {job_id}"
        )

        # Construct Hub URL
        hub_url = f"https://huggingface.co/{repo_id}"

        return ModelDownloadResponse(
            job_id=job_id,
            download_type="huggingface_url",
            download_url=hub_url,
            file_path=None,
            file_size_mb=None,
            model_name=model_name,
            metadata={
                "repo_id": repo_id,
                "num_labels": job_metadata.params.get("num_labels"),
                "training_date": job_metadata.created_at,
                "metrics": job_metadata.metrics
            },
            message=f"Model uploaded successfully to Hugging Face Hub: {hub_url}"
        )

    except ImportError:
        raise Exception(
            "huggingface_hub is not installed. "
            "Install it with: pip install huggingface_hub"
        )
    except Exception as e:
        raise Exception(f"Failed to upload to Hugging Face Hub: {str(e)}")


@router.get(
    "/{job_id}/download/file",
    summary="Download model file directly",
    description="Direct file download endpoint for model archives.",
    response_class=FileResponse
)
async def download_model_file(job_id: str):
    """
    Direct file download endpoint.

    First call /models/{job_id}/download to get the file path,
    then use this endpoint to download the actual file.

    Args:
        job_id: Job identifier

    Returns:
        FileResponse: Model archive file
    """
    try:
        job_manager = get_job_manager()
        job_metadata = job_manager.get_job(job_id)

        if not job_metadata:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job {job_id} not found"
            )

        # Look for archive file
        archive_path = Path(job_metadata.output_dir) / f"{job_id}_model.tar.gz"

        if not archive_path.exists():
            # Create archive if it doesn't exist
            model_dir = Path(job_metadata.result_dir)
            with tarfile.open(archive_path, "w:gz") as tar:
                tar.add(model_dir, arcname=os.path.basename(model_dir))

        return FileResponse(
            path=str(archive_path),
            media_type="application/gzip",
            filename=f"{job_id}_model.tar.gz"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to download file: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to download file: {str(e)}"
        )
