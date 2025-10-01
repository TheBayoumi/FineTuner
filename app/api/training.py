"""
Training API endpoints.
Designed by API Specialist for robust request handling and validation.

Endpoints:
- POST /training/start: Initiate fine-tuning job
- GET /training/{job_id}/status: Query job status
"""

import logging
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, BackgroundTasks, status

from app.schemas.training import (
    TrainingParams,
    TrainingStartResponse,
    TrainingStatusResponse
)
from app.core.job_manager import get_job_manager
from app.services.training_service import run_training


# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/training", tags=["Training"])


@router.post(
    "/start",
    response_model=TrainingStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start fine-tuning job",
    description="""
    Initiate a fine-tuning job with comprehensive hyperparameter control.

    The job runs asynchronously in the background. Use the returned job_id
    to query status via GET /training/{job_id}/status.

    **Training artifacts** are saved to `./jobs/{job_id}/results/`.

    **Supported optimizers**: AdamW, SGD, Adam, Adafactor

    **Supported strategies**: steps, epoch, no
    """
)
async def start_training(
    params: TrainingParams,
    background_tasks: BackgroundTasks
) -> TrainingStartResponse:
    """
    Start a new fine-tuning job.

    Args:
        params: Training parameters (validated by Pydantic)
        background_tasks: FastAPI background tasks manager

    Returns:
        TrainingStartResponse: Job information

    Raises:
        HTTPException 400: Invalid parameters
        HTTPException 500: Internal server error
    """
    try:
        # Get JobManager instance
        job_manager = get_job_manager()

        # Create job with metadata
        job_metadata = job_manager.create_job(
            user_id=params.user_id,
            params=params.dict(),
            output_dir=params.output_dir
        )

        # Schedule training in background
        background_tasks.add_task(
            run_training,
            job_id=job_metadata.job_id,
            params=params.dict()
        )

        logger.info(
            f"Training job {job_metadata.job_id} created for user {params.user_id}"
        )

        # Return response
        return TrainingStartResponse(
            job_id=job_metadata.job_id,
            status=job_metadata.status,
            params={
                "model_name": params.model_name,
                "num_labels": params.num_labels,
                "epochs": params.epochs,
                "learning_rate": params.learning_rate,
                "batch_size": params.batch_size
            },
            message=f"Training job {job_metadata.job_id} queued successfully",
            output_dir=job_metadata.result_dir
        )

    except ValueError as e:
        # Validation errors
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        # Internal errors
        logger.error(f"Failed to start training: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start training: {str(e)}"
        )


@router.get(
    "/{job_id}/status",
    response_model=TrainingStatusResponse,
    summary="Get training job status",
    description="""
    Query the status and metrics of a training job.

    **Status values**:
    - `queued`: Job is waiting to start
    - `running`: Training in progress
    - `completed`: Training finished successfully
    - `failed`: Training encountered an error

    **Metrics** are populated during and after training.
    """
)
async def get_training_status(job_id: str) -> TrainingStatusResponse:
    """
    Retrieve training job status and metrics.

    Args:
        job_id: Job identifier

    Returns:
        TrainingStatusResponse: Comprehensive job information

    Raises:
        HTTPException 404: Job not found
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

        # Return comprehensive status
        return TrainingStatusResponse(
            job_id=job_metadata.job_id,
            status=job_metadata.status,
            logs_path=job_metadata.logs_path,
            result_dir=job_metadata.result_dir,
            metrics=job_metadata.metrics,
            error=job_metadata.error,
            progress=job_metadata.progress,
            created_at=job_metadata.created_at,
            updated_at=job_metadata.updated_at
        )

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        # Internal errors
        logger.error(f"Failed to retrieve job status: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve job status: {str(e)}"
        )
