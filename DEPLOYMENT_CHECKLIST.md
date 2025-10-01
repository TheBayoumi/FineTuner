# FineTuner Deployment Checklist

**Pre-deployment validation and production readiness checklist**

---

## ✅ Pre-Deployment Checklist

### 1. Environment Setup

- [ ] Python 3.9+ installed
- [ ] Virtual environment created (`python -m venv venv`)
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] CUDA drivers installed (if using GPU)
- [ ] Required directories created (`jobs/`, `models/`, `data/`)

### 2. Configuration

- [ ] Copy `.env.example` to `.env`
- [ ] Configure environment variables:
  - [ ] `SERVER_HOST` and `SERVER_PORT`
  - [ ] `HUGGINGFACE_TOKEN` (if using HF Hub)
  - [ ] `CUDA_VISIBLE_DEVICES` (if using GPU)
- [ ] Review and adjust CORS settings in `app/main.py`
- [ ] Configure logging levels

### 3. Testing

- [ ] Start server: `python start_server.py`
- [ ] Verify health endpoint: `curl http://localhost:8000/health`
- [ ] Check API documentation: http://localhost:8000/docs
- [ ] Test training endpoint with sample data
- [ ] Test RAG query with Hugging Face model
- [ ] Verify job status tracking
- [ ] Test model download functionality

### 4. Security (Production Only)

- [ ] **Authentication**: Implement JWT/OAuth2 (NOT implemented)
- [ ] **Rate Limiting**: Add slowapi or similar (NOT implemented)
- [ ] **CORS**: Restrict allowed origins in production
- [ ] **HTTPS**: Configure TLS/SSL certificates
- [ ] **Input Validation**: Review all Pydantic schemas
- [ ] **File Upload**: Validate paths to prevent directory traversal
- [ ] **Secrets**: Use environment variables, never commit tokens
- [ ] **API Keys**: Implement API key authentication

### 5. Monitoring & Logging

- [ ] Configure log rotation
- [ ] Set up log aggregation (ELK, Splunk, etc.)
- [ ] Configure metrics collection (Prometheus)
- [ ] Set up alerts (PagerDuty, Opsgenie)
- [ ] Configure health check monitoring
- [ ] Set up TensorBoard access for training metrics

### 6. Performance Optimization

- [ ] Review worker count for production
- [ ] Configure connection pooling
- [ ] Implement model caching (Redis recommended)
- [ ] Set up load balancing (Nginx, HAProxy)
- [ ] Configure autoscaling (if using cloud)
- [ ] Optimize Docker image size
- [ ] Enable GPU support if available

### 7. Data Management

- [ ] Set up backup strategy for job metadata
- [ ] Configure model storage (S3/GCS/Azure recommended)
- [ ] Plan for log retention and rotation
- [ ] Set up disaster recovery plan
- [ ] Configure database for job metadata (PostgreSQL recommended)

### 8. Documentation Review

- [ ] README.md is up to date
- [ ] API examples are tested and working
- [ ] Architecture documentation is accurate
- [ ] Deployment guide is clear
- [ ] Environment variables are documented

---

## 🚀 Deployment Options

### Option 1: Local Development

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start server
python start_server.py

# Status: ✅ Ready for development
```

### Option 2: Docker Deployment

```bash
# 1. Create Dockerfile (see below)
# 2. Build image
docker build -t finetuner-api:1.0.0 .

# 3. Run container
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/jobs:/app/jobs \
  -v $(pwd)/models:/app/models \
  --name finetuner-api \
  finetuner-api:1.0.0

# Status: ✅ Ready for production
```

**Dockerfile**:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY app/ ./app/
COPY start_server.py .

# Create directories
RUN mkdir -p jobs models data

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

### Option 3: Docker Compose

```yaml
# docker-compose.yml
version: '3.8'

services:
  finetuner-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./jobs:/app/jobs
      - ./models:/app/models
      - ./data:/app/data
    environment:
      - SERVER_HOST=0.0.0.0
      - SERVER_PORT=8000
      - HUGGINGFACE_TOKEN=${HUGGINGFACE_TOKEN}
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  # Optional: Add Redis for caching
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    restart: unless-stopped

  # Optional: Add PostgreSQL for job metadata
  postgres:
    image: postgres:15-alpine
    environment:
      - POSTGRES_DB=finetuner
      - POSTGRES_USER=finetuner
      - POSTGRES_PASSWORD=${DB_PASSWORD}
    volumes:
      - postgres_data:/var/lib/postgresql/data
    restart: unless-stopped

volumes:
  postgres_data:
```

### Option 4: Kubernetes Deployment

See `ARCHITECTURE.md` for complete Kubernetes manifests.

---

## 🧪 Testing Checklist

### Manual Testing

- [ ] **Health Check**: `curl http://localhost:8000/health`
- [ ] **API Documentation**: http://localhost:8000/docs
- [ ] **Training Start**: `curl -X POST http://localhost:8000/training/start -d @examples/training_request.json`
- [ ] **Training Status**: `curl http://localhost:8000/training/{job_id}/status`
- [ ] **Model Download**: `curl http://localhost:8000/models/{job_id}/download`
- [ ] **RAG Query**: `curl -X POST http://localhost:8000/rag/query -d @examples/rag_query_request.json`

### Automated Testing (Recommended)

```bash
# Unit tests (to be implemented)
pytest tests/test_job_manager.py
pytest tests/test_training_service.py
pytest tests/test_rag_service.py

# Integration tests (to be implemented)
pytest tests/test_api_integration.py

# Load tests
locust -f tests/locustfile.py --host http://localhost:8000
```

### Performance Testing

```bash
# Benchmark API endpoints
ab -n 1000 -c 10 http://localhost:8000/health

# Monitor resource usage
docker stats finetuner-api
```

---

## 📊 Monitoring Setup

### Application Metrics

```python
# Add to app/main.py (recommended)
from prometheus_client import make_asgi_app

# Mount Prometheus metrics
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)
```

### Health Checks

- **Endpoint**: `GET /health`
- **Expected Response**: `{"status": "healthy", ...}`
- **Check Frequency**: Every 30 seconds
- **Timeout**: 10 seconds
- **Retries**: 3

### Logging

- **Application Logs**: `server.log`
- **Job Logs**: `jobs/{job_id}/training.log`
- **TensorBoard**: `jobs/{job_id}/results/logs/`

---

## 🔒 Security Checklist

### Before Production Deployment

- [ ] Enable HTTPS/TLS
- [ ] Implement authentication (JWT recommended)
- [ ] Add rate limiting (slowapi)
- [ ] Restrict CORS origins
- [ ] Validate all file paths
- [ ] Sanitize user inputs
- [ ] Use strong API keys
- [ ] Enable audit logging
- [ ] Set up firewall rules
- [ ] Review dependency vulnerabilities (`pip audit`)

### Secrets Management

```bash
# Use environment variables
export HUGGINGFACE_TOKEN="your_token_here"
export DATABASE_URL="postgresql://..."
export SECRET_KEY="your_secret_key"

# Or use secrets manager (AWS Secrets Manager, GCP Secret Manager, etc.)
```

---

## 🚨 Troubleshooting

### Common Issues

**Issue**: Server won't start
```bash
# Check Python version
python --version  # Should be 3.9+

# Check dependencies
pip list | grep fastapi

# Check port availability
netstat -an | grep 8000
```

**Issue**: Training job fails
```bash
# Check logs
cat jobs/{job_id}/training.log

# Verify dataset format
head data/sample_train.csv

# Check GPU availability (if using)
python -c "import torch; print(torch.cuda.is_available())"
```

**Issue**: Out of memory
```bash
# Reduce batch size in training params
# Enable gradient accumulation
# Use mixed precision (fp16: true)
```

**Issue**: RAG query fails
```bash
# Check model exists
ls -la jobs/{job_id}/results/

# Verify model format
cat jobs/{job_id}/results/config.json

# Check context documents are provided
```

---

## 📈 Performance Tuning

### For Development

```bash
# Single worker, auto-reload
python start_server.py
```

### For Production

```bash
# Multiple workers, no auto-reload
python start_server.py --prod --workers 4
```

### Resource Requirements

**Minimum**:
- CPU: 2 cores
- RAM: 4 GB
- Storage: 10 GB

**Recommended**:
- CPU: 4+ cores
- RAM: 16 GB
- Storage: 50 GB
- GPU: T4 or better (for training)

---

## ✅ Final Pre-Launch Checklist

- [ ] All endpoints tested and working
- [ ] Documentation is complete and accurate
- [ ] Environment variables configured
- [ ] Security measures implemented
- [ ] Monitoring and alerts set up
- [ ] Backup strategy in place
- [ ] Team trained on operations
- [ ] Rollback plan prepared
- [ ] Load testing completed
- [ ] Disaster recovery plan documented

---

## 🎯 Post-Deployment

### Immediate (First 24 hours)

- [ ] Monitor error rates
- [ ] Check response times
- [ ] Verify all endpoints are accessible
- [ ] Monitor resource usage (CPU, memory, disk)
- [ ] Review logs for errors
- [ ] Test key user workflows

### Short-term (First week)

- [ ] Analyze usage patterns
- [ ] Optimize performance bottlenecks
- [ ] Review and adjust resource allocation
- [ ] Gather user feedback
- [ ] Update documentation based on issues found

### Long-term (First month)

- [ ] Review monitoring metrics
- [ ] Plan for scaling if needed
- [ ] Implement additional features
- [ ] Optimize costs
- [ ] Conduct security audit

---

## 📞 Support Contacts

- **Technical Issues**: [your-email@example.com]
- **Security Issues**: [security@example.com]
- **Documentation**: http://localhost:8000/docs
- **GitHub Issues**: [repository-url]

---

## 🎉 Launch Command

When ready to launch:

```bash
# Development
python start_server.py

# Production (Docker)
docker-compose up -d

# Production (Kubernetes)
kubectl apply -f k8s/

# Verify deployment
curl http://localhost:8000/health
```

---

**Status**: ✅ Ready for deployment with proper configuration

**Last Updated**: 2025-10-01

**Version**: 1.0.0
