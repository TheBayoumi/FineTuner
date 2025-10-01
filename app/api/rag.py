"""
RAG (Retrieval-Augmented Generation) API endpoint.
Designed by API Specialist with RAG Specialist integration.

Endpoints:
- POST /rag/query: Query models with retrieval-augmented generation
"""

import logging
from typing import List

from fastapi import APIRouter, HTTPException, status

from app.schemas.rag import (
    RAGQueryParams,
    RAGQueryResponse,
    RetrievedDocument
)
from app.services.rag_service import perform_rag_query


# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    summary="Execute RAG query",
    description="""
    Query models using Retrieval-Augmented Generation (RAG).

    **Model sources**:
    - `fine_tuned`: Load from completed training job (./jobs/{model_id}/results/)
    - `local`: Load from local models directory (./models/{model_id}/)
    - `huggingface`: Load from Hugging Face Hub (cached in ./models/)

    **Retrieval methods**:
    - `bm25`: Term frequency-based retrieval (fast, keyword matching)
    - `semantic`: Token overlap similarity (simple semantic matching)
    - `hybrid`: Combination of BM25 and semantic (balanced)

    **Context documents**: Provide knowledge snippets for retrieval.
    If not provided, the system will use the query directly without retrieval.

    **Response includes**:
    - Generated answer
    - Retrieved documents with relevance scores
    - Model information and metadata
    - Processing time
    """
)
async def query_rag(params: RAGQueryParams) -> RAGQueryResponse:
    """
    Execute RAG query with dynamic model selection.

    Args:
        params: RAG query parameters (validated by Pydantic)

    Returns:
        RAGQueryResponse: Answer with retrieved context and metadata

    Raises:
        HTTPException 400: Invalid parameters or model not found
        HTTPException 404: Model not found
        HTTPException 500: Internal server error
    """
    try:
        # Validate context documents
        context_docs = params.context_docs
        if not context_docs or len(context_docs) == 0:
            # If no context provided, create a default message
            logger.warning("No context documents provided, using query as context")
            context_docs = [
                "No specific context was provided for this query. "
                "The model will generate a response based on its training data."
            ]

        # Execute RAG query
        logger.info(
            f"RAG query: source={params.model_source}, "
            f"model={params.model_id}, query={params.query[:50]}..."
        )

        result = perform_rag_query(
            model_source=params.model_source,
            model_id=params.model_id,
            query=params.query,
            context_docs=context_docs,
            top_k=params.top_k,
            retrieval_method=params.retrieval_method,
            max_answer_length=params.max_answer_length,
            temperature=params.temperature
        )

        # Format retrieved documents
        retrieved_docs = [
            RetrievedDocument(
                text=doc["text"],
                score=doc["score"],
                metadata=doc.get("metadata", {})
            )
            for doc in result["retrieved_docs"]
        ]

        # Return response
        return RAGQueryResponse(
            answer=result["answer"],
            retrieved_docs=retrieved_docs,
            model_used=result["model_used"],
            model_source=result["model_source"],
            confidence=result.get("confidence"),
            processing_time_ms=result["processing_time_ms"],
            metadata=result["metadata"]
        )

    except ValueError as e:
        # Model not found or validation errors
        logger.error(f"Validation error: {str(e)}")

        # Determine appropriate status code
        if "not found" in str(e).lower():
            status_code = status.HTTP_404_NOT_FOUND
        else:
            status_code = status.HTTP_400_BAD_REQUEST

        raise HTTPException(
            status_code=status_code,
            detail=str(e)
        )
    except Exception as e:
        # Internal errors
        logger.error(f"RAG query failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG query failed: {str(e)}"
        )


@router.get(
    "/health",
    summary="Check RAG service health",
    description="Health check endpoint for RAG service"
)
async def health_check():
    """
    Health check endpoint.

    Returns:
        Simple health status
    """
    return {
        "status": "healthy",
        "service": "rag",
        "message": "RAG service is operational"
    }
