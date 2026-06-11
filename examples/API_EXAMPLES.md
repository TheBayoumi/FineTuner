# API Examples

Complete examples for testing all FineTuner API endpoints.

---

## 1. Training Endpoints

### Start Training Job

**Request**:
```bash
curl -X POST "http://localhost:8000/training/start" \
  -H "Content-Type: application/json" \
  -d @examples/training_request.json
```

**Expected Response**:
```json
{
  "job_id": "job_abc123def456",
  "status": "queued",
  "params": {
    "model_name": "bert-base-uncased",
    "epochs": 5,
    "learning_rate": 2e-5,
    "batch_size": 32,
    "num_labels": 3
  },
  "message": "Training job job_abc123def456 queued successfully",
  "output_dir": "./jobs/job_abc123def456/results"
}
```

---

### Check Training Status

**Request**:
```bash
curl "http://localhost:8000/training/job_abc123def456/status"
```

**Expected Response (Running)**:
```json
{
  "job_id": "job_abc123def456",
  "status": "running",
  "logs_path": "./jobs/job_abc123def456/training.log",
  "result_dir": "./jobs/job_abc123def456/results",
  "metrics": {
    "train_loss": 0.234,
    "eval_loss": 0.198,
    "eval_accuracy": 0.923
  },
  "error": null,
  "progress": {
    "current_epoch": 3,
    "total_epochs": 5,
    "current_step": 1500,
    "total_steps": 2500
  },
  "created_at": "2025-10-01T10:30:00Z",
  "updated_at": "2025-10-01T11:15:30Z"
}
```

**Expected Response (Completed)**:
```json
{
  "job_id": "job_abc123def456",
  "status": "completed",
  "logs_path": "./jobs/job_abc123def456/training.log",
  "result_dir": "./jobs/job_abc123def456/results",
  "metrics": {
    "train_loss": 0.156,
    "eval_loss": 0.143,
    "eval_accuracy": 0.958,
    "eval_precision": 0.952,
    "eval_recall": 0.961,
    "eval_f1": 0.956
  },
  "error": null,
  "progress": {
    "current_epoch": 5,
    "total_epochs": 5,
    "current_step": 2500,
    "total_steps": 2500
  },
  "created_at": "2025-10-01T10:30:00Z",
  "updated_at": "2025-10-01T12:45:30Z"
}
```

---

## 2. Model Download Endpoints

### Download Model (Local Mode)

**Request**:
```bash
curl "http://localhost:8000/models/job_abc123def456/download"
```

**Expected Response**:
```json
{
  "job_id": "job_abc123def456",
  "download_type": "file",
  "download_url": null,
  "file_path": "./jobs/job_abc123def456/job_abc123def456_model.tar.gz",
  "file_size_mb": 438.2,
  "model_name": "bert-base-uncased",
  "metadata": {
    "num_labels": 3,
    "training_date": "2025-10-01T10:30:00Z",
    "metrics": {
      "eval_accuracy": 0.958,
      "eval_f1": 0.956
    }
  },
  "message": "Model archive created successfully at ./jobs/job_abc123def456/job_abc123def456_model.tar.gz"
}
```

---

### Download Model (Hugging Face Hub Upload)

**Request**:
```bash
curl "http://localhost:8000/models/job_abc123def456/download?hf_repo_id=myusername/my-fine-tuned-bert&hf_token=hf_xxxxxxxxxx"
```

**Expected Response**:
```json
{
  "job_id": "job_abc123def456",
  "download_type": "huggingface_url",
  "download_url": "https://huggingface.co/myusername/my-fine-tuned-bert",
  "file_path": null,
  "file_size_mb": null,
  "model_name": "bert-base-uncased",
  "metadata": {
    "repo_id": "myusername/my-fine-tuned-bert",
    "num_labels": 3,
    "training_date": "2025-10-01T10:30:00Z",
    "metrics": {
      "eval_accuracy": 0.958
    }
  },
  "message": "Model uploaded successfully to Hugging Face Hub: https://huggingface.co/myusername/my-fine-tuned-bert"
}
```

---

### Direct File Download

**Request**:
```bash
curl -O "http://localhost:8000/models/job_abc123def456/download/file"
```

This will download the tar.gz archive directly to your current directory.

---

## 3. RAG Query Endpoints

### Query with Fine-Tuned Model

**Request**:
```bash
curl -X POST "http://localhost:8000/rag/query" \
  -H "Content-Type: application/json" \
  -d @examples/rag_query_request.json
```

**Expected Response**:
```json
{
  "answer": "BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based model developed by Google that uses masked language modeling and next sentence prediction for pre-training. It employs bidirectional training to understand context from both directions and comes in Base (110M) and Large (340M) variants.",
  "retrieved_docs": [
    {
      "text": "BERT is a transformer-based model developed by Google for natural language processing.",
      "score": 0.923,
      "metadata": {
        "doc_id": "doc_0",
        "method": "semantic"
      }
    },
    {
      "text": "BERT uses masked language modeling (MLM) and next sentence prediction (NSP) for pre-training.",
      "score": 0.887,
      "metadata": {
        "doc_id": "doc_1",
        "method": "semantic"
      }
    },
    {
      "text": "BERT employs bidirectional training, which allows it to understand context from both directions.",
      "score": 0.845,
      "metadata": {
        "doc_id": "doc_3",
        "method": "semantic"
      }
    }
  ],
  "model_used": "./jobs/job_abc123def456/results",
  "model_source": "fine_tuned",
  "confidence": 0.91,
  "processing_time_ms": 234.56,
  "metadata": {
    "num_tokens": 52,
    "retrieval_method": "semantic",
    "num_retrieved": 3
  }
}
```

---

### Query with Hugging Face Model

**Request**:
```bash
curl -X POST "http://localhost:8000/rag/query" \
  -H "Content-Type: application/json" \
  -d @examples/rag_query_huggingface.json
```

**Expected Response**:
```json
{
  "answer": "Machine learning enables systems to learn from data through various approaches including supervised learning with labeled data, unsupervised learning for pattern discovery, deep learning with neural networks, and reinforcement learning through trial and error.",
  "retrieved_docs": [
    {
      "text": "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
      "score": 0.945,
      "metadata": {
        "doc_id": "doc_0",
        "method": "hybrid"
      }
    },
    {
      "text": "Supervised learning uses labeled data to train models for predictions.",
      "score": 0.812,
      "metadata": {
        "doc_id": "doc_1",
        "method": "hybrid"
      }
    },
    {
      "text": "Deep learning uses neural networks with multiple layers to learn hierarchical representations.",
      "score": 0.789,
      "metadata": {
        "doc_id": "doc_3",
        "method": "hybrid"
      }
    }
  ],
  "model_used": "bert-base-uncased",
  "model_source": "huggingface",
  "confidence": null,
  "processing_time_ms": 456.78,
  "metadata": {
    "num_tokens": 38,
    "retrieval_method": "hybrid",
    "num_retrieved": 3
  }
}
```

---

## 4. Health Check

**Request**:
```bash
curl "http://localhost:8000/health"
```

**Expected Response**:
```json
{
  "status": "healthy",
  "service": "FineTuner API",
  "jobs_tracked": 5,
  "components": {
    "api": "operational",
    "job_manager": "operational",
    "training_service": "operational",
    "rag_service": "operational"
  }
}
```

---

## 5. Root Endpoint

**Request**:
```bash
curl "http://localhost:8000/"
```

**Expected Response**:
```json
{
  "service": "FineTuner API",
  "version": "1.0.0",
  "status": "operational",
  "endpoints": {
    "training": {
      "start": "POST /training/start",
      "status": "GET /training/{job_id}/status"
    },
    "models": {
      "download": "GET /models/{job_id}/download",
      "download_file": "GET /models/{job_id}/download/file"
    },
    "rag": {
      "query": "POST /rag/query",
      "health": "GET /rag/health"
    },
    "docs": {
      "swagger": "GET /docs",
      "redoc": "GET /redoc"
    }
  },
  "message": "Visit /docs for interactive API documentation"
}
```

---

## Python Client Examples

### Using `requests` library

```python
import requests
import json

BASE_URL = "http://localhost:8000"

# 1. Start training
training_params = {
    "user_id": "python_user",
    "model_name": "bert-base-uncased",
    "dataset_path": "./data/train.csv",
    "num_labels": 2,
    "epochs": 3,
    "batch_size": 16
}

response = requests.post(
    f"{BASE_URL}/training/start",
    json=training_params
)
job_data = response.json()
job_id = job_data["job_id"]
print(f"Training started: {job_id}")

# 2. Check status
response = requests.get(f"{BASE_URL}/training/{job_id}/status")
status_data = response.json()
print(f"Status: {status_data['status']}")
print(f"Metrics: {status_data.get('metrics', {})}")

# 3. RAG query
rag_params = {
    "model_source": "huggingface",
    "model_id": "bert-base-uncased",
    "query": "What is AI?",
    "context_docs": [
        "AI is artificial intelligence.",
        "Machine learning is a subset of AI."
    ]
}

response = requests.post(
    f"{BASE_URL}/rag/query",
    json=rag_params
)
rag_result = response.json()
print(f"Answer: {rag_result['answer']}")
```

---

## Error Examples

### 404 - Job Not Found
```bash
curl "http://localhost:8000/training/nonexistent_job/status"
```

**Response**:
```json
{
  "detail": "Job nonexistent_job not found"
}
```

---

### 400 - Validation Error
```bash
curl -X POST "http://localhost:8000/training/start" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "test",
    "model_name": "bert-base-uncased",
    "dataset_path": "./data/train.csv",
    "num_labels": 1
  }'
```

**Response**:
```json
{
  "detail": [
    {
      "loc": ["body", "num_labels"],
      "msg": "ensure this value is greater than or equal to 2",
      "type": "value_error.number.not_ge"
    }
  ]
}
```

---

## Testing Workflow

Complete end-to-end testing workflow:

```bash
# 1. Start server
python app/main.py

# 2. Check health
curl "http://localhost:8000/health"

# 3. Start training job
curl -X POST "http://localhost:8000/training/start" \
  -H "Content-Type: application/json" \
  -d @examples/training_request.json \
  | jq -r '.job_id' > job_id.txt

# 4. Monitor training (repeat until completed)
JOB_ID=$(cat job_id.txt)
curl "http://localhost:8000/training/$JOB_ID/status" | jq

# 5. Download model
curl "http://localhost:8000/models/$JOB_ID/download" | jq

# 6. Query with RAG
curl -X POST "http://localhost:8000/rag/query" \
  -H "Content-Type: application/json" \
  -d @examples/rag_query_request.json \
  | jq
```

---

**All examples runnable against a local server instance.**
