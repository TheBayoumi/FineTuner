"""
Pydantic schemas for RAG endpoint.
Designed by API Specialist for dynamic model selection and querying.
"""

from typing import Optional, List, Literal, Dict, Any
from pydantic import BaseModel, Field


class RAGQueryParams(BaseModel):
    """
    Request schema for RAG query endpoint.
    Supports multiple model sources with flexible configuration.
    """
    model_source: Literal["fine_tuned", "local", "huggingface"] = Field(
        ...,
        description="Source of the model: fine_tuned (from jobs), local (./models/), or huggingface (HF Hub)"
    )
    model_id: str = Field(
        ...,
        description="Model identifier: job_id for fine_tuned, folder name for local, repo ID for huggingface"
    )
    query: str = Field(
        ...,
        min_length=1,
        description="User query for the RAG system"
    )
    context_docs: Optional[List[str]] = Field(
        None,
        description="Optional knowledge snippets to use as retrieval context"
    )

    # Advanced RAG parameters
    top_k: int = Field(
        5,
        ge=1,
        le=20,
        description="Number of documents to retrieve"
    )
    retrieval_method: Literal["bm25", "semantic", "hybrid"] = Field(
        "semantic",
        description="Retrieval algorithm to use"
    )
    max_answer_length: int = Field(
        512,
        ge=50,
        le=2048,
        description="Maximum length of generated answer"
    )
    temperature: float = Field(
        0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for generation"
    )

    class Config:
        schema_extra = {
            "example": {
                "model_source": "fine_tuned",
                "model_id": "job_abc123def456",
                "query": "What are the key features of BERT?",
                "context_docs": [
                    "BERT is a transformer-based model for NLP.",
                    "BERT uses masked language modeling for pre-training."
                ],
                "top_k": 5,
                "retrieval_method": "semantic",
                "max_answer_length": 256,
                "temperature": 0.7
            }
        }


class RetrievedDocument(BaseModel):
    """Schema for a single retrieved document"""
    text: str = Field(..., description="Document content")
    score: float = Field(..., description="Relevance score")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional document metadata")

    class Config:
        schema_extra = {
            "example": {
                "text": "BERT is a transformer-based model developed by Google.",
                "score": 0.923,
                "metadata": {"source": "wikipedia", "doc_id": "bert_overview"}
            }
        }


class RAGQueryResponse(BaseModel):
    """
    Response schema for RAG query endpoint.
    Provides comprehensive information about the generation process.
    """
    answer: str = Field(..., description="Generated answer to the query")
    retrieved_docs: List[RetrievedDocument] = Field(
        ...,
        description="Documents retrieved for context"
    )
    model_used: str = Field(..., description="Full path/identifier of the model used")
    model_source: Literal["fine_tuned", "local", "huggingface"] = Field(
        ...,
        description="Source type of the loaded model"
    )
    confidence: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Confidence score for the answer (if available)"
    )
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the generation"
    )

    class Config:
        schema_extra = {
            "example": {
                "answer": "BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based model that uses masked language modeling and next sentence prediction for pre-training.",
                "retrieved_docs": [
                    {
                        "text": "BERT is a transformer-based model developed by Google.",
                        "score": 0.923,
                        "metadata": {"source": "doc1"}
                    },
                    {
                        "text": "BERT uses masked language modeling for pre-training.",
                        "score": 0.887,
                        "metadata": {"source": "doc2"}
                    }
                ],
                "model_used": "./jobs/job_abc123def456/results",
                "model_source": "fine_tuned",
                "confidence": 0.91,
                "processing_time_ms": 234.56,
                "metadata": {
                    "num_tokens": 45,
                    "retrieval_method": "semantic"
                }
            }
        }
