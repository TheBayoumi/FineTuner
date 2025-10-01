"""
Training service for Hugging Face model fine-tuning.
Designed by ML Specialist for production-grade model training with comprehensive
hyperparameter control, metrics tracking, and reproducibility.

Key features:
- Hugging Face Trainer API integration
- Custom callbacks for metrics tracking
- Reproducible training (seed setting)
- Comprehensive error handling
- Progress tracking via JobManager
"""

import os
import json
import logging
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    EvalPrediction
)
from datasets import load_dataset, Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from app.core.job_manager import get_job_manager, JobMetadata


# Configure logging
logger = logging.getLogger(__name__)


class JobTrackerCallback(TrainerCallback):
    """
    Custom Trainer callback for real-time job tracking.
    Updates JobManager with metrics and progress during training.
    """

    def __init__(self, job_id: str):
        """
        Initialize callback with job ID.

        Args:
            job_id: Training job identifier
        """
        self.job_id = job_id
        self.job_manager = get_job_manager()

    def on_train_begin(self, args, state, control, **kwargs):
        """Called when training begins"""
        self.job_manager.update_status(self.job_id, "running")
        logger.info(f"Job {self.job_id}: Training started")

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Called when logs are produced"""
        if logs:
            # Update metrics in JobManager
            self.job_manager.update_metrics(self.job_id, logs)

            # Update progress
            progress = {
                "current_step": state.global_step,
                "total_steps": state.max_steps,
                "current_epoch": state.epoch if state.epoch else 0,
                "total_epochs": args.num_train_epochs
            }
            self.job_manager.update_progress(self.job_id, progress)

    def on_train_end(self, args, state, control, **kwargs):
        """Called when training ends"""
        logger.info(f"Job {self.job_id}: Training completed")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Called after evaluation"""
        if metrics:
            self.job_manager.update_metrics(self.job_id, metrics)


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility across all libraries.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(pred: EvalPrediction) -> Dict[str, float]:
    """
    Compute evaluation metrics for classification tasks.

    Args:
        pred: Predictions from model

    Returns:
        Dictionary of metrics
    """
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def load_and_prepare_dataset(
    dataset_path: str,
    tokenizer,
    max_seq_length: int,
    num_labels: int
) -> tuple[Dataset, Dataset]:
    """
    Load dataset from file and prepare for training.

    Supports CSV and JSON formats with automatic format detection.

    Args:
        dataset_path: Path to dataset file
        tokenizer: Hugging Face tokenizer
        max_seq_length: Maximum sequence length
        num_labels: Number of classification labels

    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    # Detect file format
    file_ext = Path(dataset_path).suffix.lower()

    if file_ext == ".csv":
        dataset = load_dataset("csv", data_files=dataset_path)
    elif file_ext == ".json":
        dataset = load_dataset("json", data_files=dataset_path)
    else:
        raise ValueError(f"Unsupported file format: {file_ext}. Use CSV or JSON.")

    # Extract the actual dataset (load_dataset returns DatasetDict with 'train' key)
    if isinstance(dataset, dict) and "train" in dataset:
        # Single file loaded - extract the 'train' split
        raw_dataset = dataset["train"]
    elif isinstance(dataset, dict) and "test" in dataset:
        # Multiple splits already exist - use them directly
        raw_dataset = dataset
    else:
        # Shouldn't happen, but handle edge case
        raw_dataset = dataset

    def tokenize_function(examples):
        """Tokenize text inputs"""
        # Assumes columns: 'text' for input, 'label' for target
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=max_seq_length
        )

    # Check if we have pre-split data or need to split
    if isinstance(raw_dataset, dict) and "train" in raw_dataset and "test" in raw_dataset:
        # Already has train/test splits - tokenize each
        tokenized_train = raw_dataset["train"].map(tokenize_function, batched=True)
        tokenized_eval = raw_dataset["test"].map(tokenize_function, batched=True)
        train_dataset = tokenized_train
        eval_dataset = tokenized_eval
    else:
        # Single dataset - split then tokenize
        # First split the raw data
        split_dataset = raw_dataset.train_test_split(test_size=0.1, seed=42)

        # Then tokenize both splits
        train_dataset = split_dataset["train"].map(tokenize_function, batched=True)
        eval_dataset = split_dataset["test"].map(tokenize_function, batched=True)

    return train_dataset, eval_dataset


def configure_training_arguments(
    job_metadata: JobMetadata,
    params: Dict[str, Any]
) -> TrainingArguments:
    """
    Configure Hugging Face TrainingArguments from parameters.

    Args:
        job_metadata: Job metadata with output paths
        params: Training hyperparameters

    Returns:
        TrainingArguments: Configured training arguments
    """
    # Map optimizer type to Hugging Face format
    optimizer_map = {
        "AdamW": "adamw_torch",
        "Adam": "adam",
        "SGD": "sgd",
        "Adafactor": "adafactor"
    }

    optimizer = optimizer_map.get(params.get("optimizer_type", "AdamW"), "adamw_torch")

    # Configure training arguments
    training_args = TrainingArguments(
        output_dir=job_metadata.result_dir,
        num_train_epochs=params.get("epochs", 3),
        per_device_train_batch_size=params.get("batch_size", 16),
        per_device_eval_batch_size=params.get("batch_size", 16),
        learning_rate=params.get("learning_rate", 5e-5),
        weight_decay=params.get("weight_decay", 0.01),
        warmup_steps=params.get("warmup_steps", 500),
        logging_dir=str(Path(job_metadata.output_dir) / "logs"),
        logging_steps=params.get("logging_steps", 100),
        evaluation_strategy=params.get("evaluation_strategy", "epoch"),
        save_strategy=params.get("save_strategy", "epoch"),
        save_total_limit=3,  # Keep only 3 best checkpoints
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=params.get("fp16", False),
        gradient_accumulation_steps=params.get("gradient_accumulation_steps", 1),
        optim=optimizer,
        seed=params.get("seed", 42),
        report_to=["tensorboard"],  # Enable TensorBoard logging
        disable_tqdm=False,  # Show progress bars
    )

    # Add conditional arguments
    if params.get("evaluation_strategy") == "steps":
        training_args.eval_steps = params.get("eval_steps", 500)

    if params.get("save_strategy") == "steps":
        training_args.save_steps = params.get("save_steps", 500)

    return training_args


def run_training(job_id: str, params: Dict[str, Any]) -> None:
    """
    Execute fine-tuning job with comprehensive error handling.

    This is the main training function called by background tasks.

    Args:
        job_id: Unique job identifier
        params: Training parameters dictionary

    Raises:
        Exception: Any training errors are caught and logged to JobManager
    """
    job_manager = get_job_manager()
    job_metadata = job_manager.get_job(job_id)

    if not job_metadata:
        raise ValueError(f"Job {job_id} not found in JobManager")

    # Configure file logging
    log_file = Path(job_metadata.logs_path)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(file_handler)

    try:
        logger.info(f"Starting training job {job_id}")
        logger.info(f"Parameters: {json.dumps(params, indent=2)}")

        # Set reproducibility seeds
        seed = params.get("seed", 42)
        set_seed(seed)
        logger.info(f"Random seed set to {seed}")

        # Load model and tokenizer
        model_name = params["model_name"]
        num_labels = params["num_labels"]

        logger.info(f"Loading model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )

        # Load and prepare dataset
        logger.info(f"Loading dataset: {params['dataset_path']}")
        train_dataset, eval_dataset = load_and_prepare_dataset(
            params["dataset_path"],
            tokenizer,
            params.get("max_seq_length", 128),
            num_labels
        )
        logger.info(f"Train samples: {len(train_dataset)}, Eval samples: {len(eval_dataset)}")

        # Configure training arguments
        training_args = configure_training_arguments(job_metadata, params)

        # Initialize Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,
            callbacks=[JobTrackerCallback(job_id)]
        )

        # Start training
        logger.info("Training started...")
        job_manager.update_status(job_id, "running")

        train_result = trainer.train()

        # Save final model and tokenizer
        logger.info(f"Saving final model to {job_metadata.result_dir}")
        trainer.save_model(job_metadata.result_dir)
        tokenizer.save_pretrained(job_metadata.result_dir)

        # Save training metrics
        metrics_file = Path(job_metadata.result_dir) / "training_metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(train_result.metrics, f, indent=2)

        # Save hyperparameters for reproducibility
        config_file = Path(job_metadata.result_dir) / "training_config.json"
        with open(config_file, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2)

        # Run final evaluation
        logger.info("Running final evaluation...")
        eval_metrics = trainer.evaluate()

        # Update job as completed
        job_manager.update_metrics(job_id, eval_metrics)
        job_manager.update_status(job_id, "completed")

        logger.info(f"Training completed successfully for job {job_id}")
        logger.info(f"Final metrics: {json.dumps(eval_metrics, indent=2)}")

    except Exception as e:
        error_msg = f"Training failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        job_manager.update_status(job_id, "failed", error=error_msg)
        raise

    finally:
        # Clean up logging handler
        logger.removeHandler(file_handler)
        file_handler.close()
