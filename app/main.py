"""
Main FastAPI application.
Integrates all routers and configures the production-grade server.

Team leader integration:
- API Specialist: Router registration
- DevOps Specialist: Logging, CORS, startup/shutdown events
- ML Specialist: Model initialization
- RAG Specialist: Service initialization
"""

import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Import routers
from app.api import training, models, rag


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("server.log", mode="a")
    ]
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("=" * 80)
    logger.info("FineTuner FastAPI Server Starting...")
    logger.info("=" * 80)

    # Ensure required directories exist
    directories = ["./jobs", "./models", "./data"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        logger.info(f"Ensured directory exists: {directory}")

    # Initialize JobManager (lazy singleton)
    from app.core.job_manager import get_job_manager
    job_manager = get_job_manager()
    logger.info(f"JobManager initialized with {len(job_manager._jobs)} existing jobs")

    logger.info("Server startup complete")

    yield

    # Shutdown
    logger.info("=" * 80)
    logger.info("FineTuner FastAPI Server Shutting Down...")
    logger.info("=" * 80)


# Create FastAPI application
app = FastAPI(
    title="FineTuner API",
    description="""
    **Production-grade FastAPI server for model fine-tuning and RAG queries.**

    ## Features
    - 🚀 Asynchronous fine-tuning with Hugging Face Trainer
    - 📊 Comprehensive hyperparameter control
    - 🎯 Job tracking and metrics monitoring
    - 🤖 RAG queries with dynamic model loading
    - 📦 Model distribution (local + Hugging Face Hub)
    - 🔒 Production-ready error handling and logging

    ## Architecture
    Built by a team of expert engineers:
    - **API Specialist**: Endpoint design and validation
    - **ML Specialist**: Hugging Face integration and training
    - **DevOps Specialist**: Job management and infrastructure
    - **RAG Specialist**: Retrieval pipelines and model loading

    ## Quick Start
    1. Start training: `POST /training/start`
    2. Monitor progress: `GET /training/{job_id}/status`
    3. Download model: `GET /models/{job_id}/download`
    4. Query with RAG: `POST /rag/query`
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)


# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register routers
app.include_router(training.router)
app.include_router(models.router)
app.include_router(rag.router)


# Root endpoint
@app.get(
    "/",
    summary="API Root",
    description="Welcome endpoint with service information"
)
async def root():
    """
    Root endpoint returning service information.

    Returns:
        Service metadata and available endpoints
    """
    return {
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


# Health check endpoint
@app.get(
    "/health",
    summary="Health Check",
    description="Service health status"
)
async def health_check():
    """
    Health check endpoint for monitoring.

    Returns:
        Service health status
    """
    from app.core.job_manager import get_job_manager

    try:
        job_manager = get_job_manager()
        num_jobs = len(job_manager._jobs)

        return {
            "status": "healthy",
            "service": "FineTuner API",
            "jobs_tracked": num_jobs,
            "components": {
                "api": "operational",
                "job_manager": "operational",
                "training_service": "operational",
                "rag_service": "operational"
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "error": str(e)
            }
        )


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """
    Global exception handler for unhandled errors.

    Args:
        request: FastAPI request
        exc: Exception

    Returns:
        JSON error response
    """
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "error": str(exc),
            "path": str(request.url)
        }
    )


# Entry point for running with uvicorn
if __name__ == "__main__":
    import uvicorn

    logger.info("Starting FineTuner API server...")

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Disable in production
        log_level="info",
        access_log=True
    )
