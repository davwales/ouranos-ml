import structlog
from openai.types.embedding_create_params import EmbeddingCreateParams

from ouranos_ml.features.embeddings.create_embeddings.schemas import (
    CreateEmbeddingsRequest,
    CreateEmbeddingsResponse,
    Embedding,
    Usage,
)
from ouranos_ml.shared.infra.clients.llm_client import get_openai_client
from ouranos_ml.shared.single_machine import Workload, exclusive

logger = structlog.get_logger(__name__)


def _input_count(input_value: str | list[str]) -> int:
    """Count embedding inputs, treating a bare string as a single input."""
    return len(input_value) if isinstance(input_value, list) else 1


def _to_create_params(request: CreateEmbeddingsRequest) -> EmbeddingCreateParams:
    """Build the upstream request; unset optional fields are left out rather than sent as ``null``.

    Leaving ``encoding_format`` out lets the SDK fetch base64 and decode it to floats; an explicit
    format is returned untouched, so ``base64`` passes through as a string.
    """
    params = EmbeddingCreateParams(model=request.model, input=request.input)
    if request.dimensions is not None:
        params["dimensions"] = request.dimensions
    if request.encoding_format is not None:
        params["encoding_format"] = request.encoding_format
    return params


async def handle(request: CreateEmbeddingsRequest) -> CreateEmbeddingsResponse:
    """Creates embeddings for the given input using the LLM service."""
    logger.debug("embeddings requested", model=request.model, input_count=_input_count(request.input))

    try:
        client = get_openai_client()
        async with exclusive(Workload.TEXT):
            response = await client.embeddings.create(**_to_create_params(request))
    except Exception:
        logger.error("embeddings upstream failed", model=request.model, exc_info=True)
        raise

    logger.debug("embeddings complete", model=request.model, total_tokens=response.usage.total_tokens)
    return CreateEmbeddingsResponse(
        model=response.model,
        data=[Embedding(index=e.index, embedding=e.embedding) for e in response.data],
        usage=Usage(prompt_tokens=response.usage.prompt_tokens, total_tokens=response.usage.total_tokens),
    )
