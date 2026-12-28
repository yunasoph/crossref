"""CPU-first ONNX query encoders, reranker, NLI verifier, and hybrid RRF retrieval."""

from backend.retrieval.encoders import (
    EncodedQuery,
    OnnxQueryEncoderService,
    QueryEncoderProtocol,
    SiglipOnnxTextEncoder,
)
from backend.retrieval.nli_verifier import (
    AnswerVerificationResult,
    NliScores,
    NliVerifierProtocol,
    OnnxDebertaNliVerifier,
    SentenceVerification,
)
from backend.retrieval.reranker import OnnxCrossEncoderReranker, RerankerProtocol

__all__ = [
    "AnswerVerificationResult",
    "EncodedQuery",
    "NliScores",
    "NliVerifierProtocol",
    "OnnxCrossEncoderReranker",
    "OnnxDebertaNliVerifier",
    "OnnxQueryEncoderService",
    "QueryEncoderProtocol",
    "RerankerProtocol",
    "SentenceVerification",
    "SiglipOnnxTextEncoder",
]
