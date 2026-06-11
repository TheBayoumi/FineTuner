# FineTuner API

**A FastAPI server for fine-tuning Hugging Face sequence-classification models and running RAG queries — built as a local/self-hosted workflow, not a hosted service.**

This is a personal portfolio project demonstrating model-adaptation engineering: dataset
preparation, training configuration, background job tracking, evaluation metrics, and
retrieval-augmented querying against the resulting models.

---

## 🚀 Features

- **Asynchronous Fine-Tuning**: Background training of Hugging Face sequence-classification models with the `Trainer` API
- **Hyperparameter Control**: Optimizer, learning rate, batch size, epochs, warmup, weight decay, and seed via the request payload
- **Job Tracking**: Real-time status monitoring with metrics and progress via a custom `TrainerCallback`
- **Evaluation Metrics**: Accuracy, precision, recall, and F1 computed during training via `compute_metrics`
- **Dynamic Model Loading**: Load models from fine-tuned jobs, local storage, or Hugging Face Hub
- **RAG Queries**: BM25, semantic, and hybrid retrieval modes over provided context documents
- **Model Distribution**: Local download or Hugging Face Hub upload
- **Structured Logging & Error Handling**: Multi-level logging and typed error responses throughout

---

## 📋 Architecture

```
FineTuner/
├── app/
│   ├── api/              # API endpoints
│   │   ├── training.py   # Training endpoints
│   │   ├── models.py     # Model download endpoints
│   │   └── rag.py        # RAG query endpoints
│   ├── services/         # Business logic
│   │   ├── training_service.py   # Fine-tuning implementation
│   │   └── rag_service.py        # RAG implementation
│   ├── core/             # Core utilities
│   │   └── job_manager.py        # Job tracking system
│   ├── schemas/          # Pydantic models
│   │   ├── training.py
│   │   ├── models.py
│   │   └── rag.py
│   └── main.py           # FastAPI application
├── jobs/                 # Training job artifacts
├── models/               # Model storage
├── data/                 # Dataset storage
└── requirements.txt
```

---

## 🛠️ Installation

### Prerequisites
- Python 3.9+
- CUDA-compatible GPU (optional, for faster training)

### Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd FineTuner
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment (optional)**
```bash
cp .env.example .env
# Edit .env with your settings
```

---

## 🏃 Running the Server

### Development Mode
```bash
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Or use the built-in runner:
```bash
python app/main.py
```

### Multi-Worker Mode
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

The server will be available at:
- API: `http://localhost:8000`
- Interactive docs: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## 📖 API Documentation

### 1. Start Training Job

**Endpoint**: `POST /training/start`

**Request Body**:
```json
{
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
```

**Response**:
```json
{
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
```

---

### 2. Check Training Status

**Endpoint**: `GET /training/{job_id}/status`

**Response**:
```json
{
  "job_id": "job_abc123def456",
  "status": "running",
  "logs_path": "./jobs/job_abc123def456/training.log",
  "result_dir": "./jobs/job_abc123def456/results",
  "metrics": {
    "eval_loss": 0.234,
    "eval_accuracy": 0.923,
    "train_loss": 0.189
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

---

### 3. Download Model

**Endpoint**: `GET /models/{job_id}/download`

**Query Parameters**:
- `hf_repo_id` (optional): Hugging Face repository ID for upload
- `hf_token` (optional): Hugging Face API token

**Response (Local Mode)**:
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
    "training_date": "2025-10-01",
    "metrics": {"eval_accuracy": 0.923}
  },
  "message": "Model archive created successfully"
}
```

**Response (Hugging Face Mode)**:
```json
{
  "job_id": "job_abc123def456",
  "download_type": "huggingface_url",
  "download_url": "https://huggingface.co/username/model-name",
  "file_path": null,
  "file_size_mb": null,
  "model_name": "bert-base-uncased",
  "metadata": {
    "repo_id": "username/model-name",
    "num_labels": 3
  },
  "message": "Model uploaded successfully to Hugging Face Hub"
}
```

---

### 4. RAG Query

**Endpoint**: `POST /rag/query`

**Request Body**:
```json
{
  "model_source": "fine_tuned",
  "model_id": "job_abc123def456",
  "query": "What are the key features of BERT?",
  "context_docs": [
    "BERT is a transformer-based model for NLP.",
    "BERT uses masked language modeling for pre-training.",
    "BERT was developed by Google in 2018."
  ],
  "top_k": 5,
  "retrieval_method": "semantic",
  "max_answer_length": 256,
  "temperature": 0.7
}
```

**Response**:
```json
{
  "answer": "BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based model that uses masked language modeling...",
  "retrieved_docs": [
    {
      "text": "BERT is a transformer-based model for NLP.",
      "score": 0.923,
      "metadata": {"doc_id": "doc_0", "method": "semantic"}
    },
    {
      "text": "BERT uses masked language modeling for pre-training.",
      "score": 0.887,
      "metadata": {"doc_id": "doc_1", "method": "semantic"}
    }
  ],
  "model_used": "./jobs/job_abc123def456/results",
  "model_source": "fine_tuned",
  "confidence": 0.91,
  "processing_time_ms": 234.56,
  "metadata": {
    "num_tokens": 45,
    "retrieval_method": "semantic",
    "num_retrieved": 2
  }
}
```

---

## 🧪 Testing with curl

### Start Training
```bash
curl -X POST "http://localhost:8000/training/start" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "test_user",
    "model_name": "bert-base-uncased",
    "dataset_path": "./data/train.csv",
    "num_labels": 2,
    "epochs": 3
  }'
```

### Check Status
```bash
curl "http://localhost:8000/training/job_abc123/status"
```

### RAG Query
```bash
curl -X POST "http://localhost:8000/rag/query" \
  -H "Content-Type: application/json" \
  -d '{
    "model_source": "huggingface",
    "model_id": "bert-base-uncased",
    "query": "What is machine learning?",
    "context_docs": ["Machine learning is a subset of AI."]
  }'
```

---

## 📊 Dataset Format

### CSV Format
```csv
text,label
"This is a positive example",1
"This is a negative example",0
```

### JSON Format
```json
[
  {"text": "This is a positive example", "label": 1},
  {"text": "This is a negative example", "label": 0}
]
```

---

## 🔧 Configuration

### Environment Variables
See [.env.example](.env.example) for all available configuration options.

### Training Hyperparameters
All Hugging Face Trainer parameters are supported:
- `learning_rate`: 1e-6 to 1e-3 (default: 5e-5)
- `batch_size`: 8, 16, 32, 64 (default: 16)
- `epochs`: 1-10 (default: 3)
- `optimizer_type`: AdamW, SGD, Adam, Adafactor
- `warmup_steps`: 0-5000 (default: 500)
- `weight_decay`: 0.0-0.1 (default: 0.01)

---

## 🚨 Error Handling

The API provides comprehensive error messages:

- **400 Bad Request**: Invalid parameters or validation errors
- **404 Not Found**: Job or model not found
- **500 Internal Server Error**: Training or processing failures

All errors include detailed messages for debugging.

---

## 📝 Logging

Logs are written to:
- **Console**: Real-time output
- **server.log**: Persistent application logs
- **./jobs/{job_id}/training.log**: Per-job training logs
- **./jobs/{job_id}/results/logs/**: TensorBoard logs

---

## 🔐 Security Notes

For production deployment:
1. Configure CORS properly in [app/main.py](app/main.py)
2. Add authentication middleware
3. Use HTTPS/TLS
4. Secure sensitive environment variables
5. Implement rate limiting
6. Validate file uploads

---

## ⚠️ Limitations

- **Sequence classification only** — training targets `AutoModelForSequenceClassification`
  (e.g., sentiment/intent/text classification). This is **not** an LLM instruction-tuning
  or LoRA/PEFT framework.
- **Not deployed anywhere** — this is a local workflow; there is no hosted instance,
  load testing, or production deployment behind it.
- **No authentication** — the API is open by default and intended for local or
  private-network use only (see Security Notes above before exposing it).
- **In-process job manager** — jobs are tracked in local files, not a distributed queue;
  one machine, one worker model.
- **RAG retrieval is in-memory per request** — context documents are supplied with the
  query; there is no persistent vector database in this project.

## 🖥️ Hardware & Resources

- **CPU-only works** for small models (e.g., `distilbert-base-uncased`) and small datasets,
  just slowly.
- **A CUDA GPU is recommended** for anything beyond toy datasets; set
  `CUDA_VISIBLE_DEVICES` in `.env`.
- Disk usage grows under `./jobs` and `./models` with each training run — both are
  gitignored and safe to clean.

## 🔁 Reproducibility

- **Seeds**: every training request accepts a `seed` (default 42), applied to Python,
  NumPy, and PyTorch (`set_seed` in `training_service.py`).
- **Pinned dependencies**: `requirements.txt` pins exact versions
  (transformers 4.37.2, torch 2.1.2, datasets 2.16.1, etc.).
- **Environment**: copy `.env.example` to `.env`; all defaults are documented there.
- **Metrics**: evaluation metrics are computed identically across runs via
  `compute_metrics`, so runs with the same seed, data, and config are comparable.

---

## 📄 License

MIT License — see [LICENSE](LICENSE).

---

## 🤖 Development Approach

This project was developed using AI-assisted coding workflows, with architecture,
scope, and review directed by the author ([@TheBayoumi](https://github.com/TheBayoumi)).

---

## 📞 Support

For issues or questions:
- GitHub Issues: https://github.com/TheBayoumi/FineTuner/issues
- Local API docs (when running): http://localhost:8000/docs
