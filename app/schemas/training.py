"""
Pydantic schemas for training endpoints.
Designed by API Specialist for robust request/response validation.
"""

from typing import Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, validator


class TrainingParams(BaseModel):
    """
    Comprehensive training parameters schema for fine-tuning jobs.
    Enforces validation rules and provides sensible defaults.
    """
    user_id: str = Field(..., description="Unique identifier for the user initiating training")
    model_name: str = Field(..., description="Hugging Face model identifier (e.g., 'bert-base-uncased')")
    dataset_path: str = Field(..., description="Path to training dataset (CSV/JSON) or upload location")
    num_labels: int = Field(..., ge=2, description="Number of classification labels (must be >= 2)")

    # Core hyperparameters
    learning_rate: float = Field(5e-5, gt=0, description="Learning rate for optimizer")
    batch_size: int = Field(16, ge=1, description="Training batch size per device")
    epochs: int = Field(3, ge=1, description="Number of training epochs")

    # Optimizer configuration
    optimizer_type: Literal["AdamW", "SGD", "Adam", "Adafactor"] = Field(
        "AdamW",
        description="Optimizer algorithm"
    )
    warmup_steps: int = Field(500, ge=0, description="Number of warmup steps for learning rate scheduler")
    weight_decay: float = Field(0.01, ge=0, description="Weight decay for regularization")

    # Logging and checkpointing
    logging_steps: int = Field(100, ge=1, description="Log metrics every N steps")
    save_strategy: Literal["steps", "epoch", "no"] = Field(
        "epoch",
        description="When to save checkpoints"
    )
    evaluation_strategy: Literal["steps", "epoch", "no"] = Field(
        "epoch",
        description="When to run evaluation"
    )
    eval_steps: Optional[int] = Field(None, ge=1, description="Evaluate every N steps (required if evaluation_strategy='steps')")
    save_steps: Optional[int] = Field(None, ge=1, description="Save checkpoint every N steps (required if save_strategy='steps')")

    # Output configuration
    output_dir: Optional[str] = Field(None, description="Override default output directory (./jobs/{job_id}/results)")

    # Additional training parameters
    max_seq_length: int = Field(128, ge=1, le=512, description="Maximum sequence length for tokenization")
    gradient_accumulation_steps: int = Field(1, ge=1, description="Accumulate gradients over N steps")
    fp16: bool = Field(False, description="Enable mixed precision training (requires CUDA)")
    seed: int = Field(42, description="Random seed for reproducibility")

    @validator('eval_steps')
    def validate_eval_steps(cls, v, values):
        """Ensure eval_steps is provided when evaluation_strategy is 'steps'"""
        if values.get('evaluation_strategy') == 'steps' and v is None:
            raise ValueError("eval_steps must be provided when evaluation_strategy='steps'")
        return v

    @validator('save_steps')
    def validate_save_steps(cls, v, values):
        """Ensure save_steps is provided when save_strategy is 'steps'"""
        if values.get('save_strategy') == 'steps' and v is None:
            raise ValueError("save_steps must be provided when save_strategy='steps'")
        return v

    class Config:
        schema_extra = {
            "example": {
                "user_id": "user_12345",
                "model_name": "bert-base-uncased",
                "dataset_path": "./data/train.csv",
                "num_labels": 3,
                "learning_rate": 2e-5,
                "batch_size": 32,
                "epochs": 5,
                "optimizer_type": "AdamW",
                "warmup_steps": 1000,
                "weight_decay": 0.01,
                "logging_steps": 50,
                "save_strategy": "epoch",
                "evaluation_strategy": "epoch",
                "max_seq_length": 256,
                "seed": 42
            }
        }


class TrainingStartResponse(BaseModel):
    """Response model for training job initiation"""
    job_id: str = Field(..., description="Unique job identifier")
    status: Literal["queued", "running", "completed", "failed"] = Field(..., description="Current job status")
    params: Dict[str, Any] = Field(..., description="Sanitized training parameters")
    message: str = Field(..., description="Human-readable status message")
    output_dir: str = Field(..., description="Path to job artifacts")

    class Config:
        schema_extra = {
            "example": {
                "job_id": "job_abc123def456",
                "status": "queued",
                "params": {
                    "model_name": "bert-base-uncased",
                    "epochs": 5,
                    "learning_rate": 2e-5
                },
                "message": "Training job queued successfully",
                "output_dir": "./jobs/job_abc123def456/results"
            }
        }


class TrainingStatusResponse(BaseModel):
    """Response model for training job status queries"""
    job_id: str = Field(..., description="Job identifier")
    status: Literal["queued", "running", "completed", "failed"] = Field(..., description="Current job status")
    logs_path: str = Field(..., description="Path to training logs")
    result_dir: str = Field(..., description="Path to model artifacts")
    metrics: Optional[Dict[str, Any]] = Field(None, description="Training metrics (if available)")
    error: Optional[str] = Field(None, description="Error message (if failed)")
    progress: Optional[Dict[str, Any]] = Field(None, description="Training progress information")
    created_at: str = Field(..., description="Job creation timestamp")
    updated_at: str = Field(..., description="Last update timestamp")

    class Config:
        schema_extra = {
            "example": {
                "job_id": "job_abc123def456",
                "status": "running",
                "logs_path": "./jobs/job_abc123def456/training.log",
                "result_dir": "./jobs/job_abc123def456/results",
                "metrics": {
                    "eval_loss": 0.234,
                    "eval_accuracy": 0.923,
                    "train_loss": 0.189
                },
                "error": None,
                "progress": {
                    "current_epoch": 3,
                    "total_epochs": 5,
                    "current_step": 1500,
                    "total_steps": 2500
                },
                "created_at": "2025-10-01T10:30:00Z",
                "updated_at": "2025-10-01T11:15:30Z"
            }
        }
