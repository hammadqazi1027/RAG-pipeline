"""
rag_engine.py — The core RAG pipeline: embed → retrieve → generate.

This module owns:
  1. The embedding model (sentence-transformers, loaded once and cached)
  2. The retrieval step (vector search via VectorStore)
  3. The generation step (Groq LLM, with a demo fallback if no API key)

Design principles:
  - The embedding model is a module-level singleton to avoid reloading on
    every request.
  - Generation is streaming-capable (yields tokens as they arrive from Groq).
  - If no GROQ_API_KEY is present the engine runs in DEMO MODE, returning a
    simulated response that clearly explains the situation.
"""

import logging
import os
import textwrap
import warnings
from typing import List, Dict, Any, Generator, Optional

# ── Suppress harmless warnings from transformers / huggingface_hub ────────────
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # Avoids deadlock warning
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message=".*position_ids.*")
warnings.filterwarnings("ignore", message=".*unauthenticated.*")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")

from sentence_transformers import SentenceTransformer

import config
from vector_store import VectorStore

logger = logging.getLogger(__name__)

# ── Embedding model singleton ─────────────────────────────────────────────────
# Loaded once at module import time to avoid repeated disk reads.
_embedding_model: Optional[SentenceTransformer] = None


def _get_embedding_model() -> SentenceTransformer:
    """
    Lazy-load the embedding model (cached after first call).
    Stdout/stderr are redirected during load to suppress the verbose
    'BertModel LOAD REPORT' and HF Hub unauthenticated-request messages
    that sentence-transformers prints unconditionally.
    """
    global _embedding_model
    if _embedding_model is None:
        import io, sys
        logger.info("Loading embedding model: %s", config.EMBEDDING_MODEL)
        _devnull = io.StringIO()
        _old_stdout, _old_stderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = _devnull
        try:
            _embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        finally:
            sys.stdout, sys.stderr = _old_stdout, _old_stderr
        logger.info("Embedding model loaded successfully.")
    return _embedding_model


# ── Embedding helpers ─────────────────────────────────────────────────────────

def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Convert a list of strings into dense embedding vectors.

    Args:
        texts: Plain-text strings to embed.

    Returns:
        List of float vectors, one per input string.
    """
    model = _get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    return embed_texts([query])[0]


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(
    query: str,
    vector_store: VectorStore,
    top_k: int = config.TOP_K_RESULTS,
    doc_id: Optional[int] = None,
    source_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Embed the user query and retrieve the top-K most similar document chunks.

    Args:
        query:         The user's natural-language question.
        vector_store:  Connected VectorStore instance.
        top_k:         Maximum number of chunks to retrieve.
        doc_id:        Optional document ID to limit search to one document.
        source_filter: Optional filename to limit search (legacy support).

    Returns:
        List of result dicts: {text, source, page, chunk_index, doc_id, score}
        Sorted by descending cosine similarity score.
    """
    query_vec = embed_query(query)
    results = vector_store.search(
        query_embedding=query_vec,
        top_k=top_k,
        doc_id=doc_id,
        source_filter=source_filter,
    )
    # Filter out low-confidence matches (cosine similarity < 0.25)
    results = [r for r in results if r["score"] >= 0.25]
    logger.info("Retrieved %d relevant chunks for query.", len(results))
    return results


# ── Prompt building ───────────────────────────────────────────────────────────

_SYSTEM_PROMPT = textwrap.dedent("""
    You are a precise, factual assistant. Your ONLY job is to answer the user's
    question using the context passages provided below. Follow these rules strictly:

    1. Base your answer EXCLUSIVELY on the provided context. Do not use outside knowledge.
    2. If the context does not contain enough information to answer, say so clearly.
    3. Cite the source file and page number when referencing specific information.
    4. Be concise, accurate, and well-structured. Use bullet points or numbered lists
       when appropriate to improve readability.
    5. Never fabricate information or speculate beyond the given context.
""").strip()


def _build_context_block(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a numbered context block for the LLM prompt."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk["source"]
        page = chunk.get("page", 0)
        score = chunk.get("score", 0)
        page_info = f", page {page}" if page else ""
        blocks.append(
            f"[Context {i}] (source: {source}{page_info}, relevance: {score:.2f})\n"
            f"{chunk['text']}"
        )
    return "\n\n" + "\n\n---\n\n".join(blocks) + "\n"


# ── Generation ────────────────────────────────────────────────────────────────

def generate_answer(
    query: str,
    chunks: List[Dict[str, Any]],
) -> Generator[str, None, None]:
    """
    Generate a streamed answer grounded in the retrieved chunks.

    If GROQ_API_KEY is not set, yields a demo response explaining the situation.

    Args:
        query:  The user's question.
        chunks: Retrieved context chunks from the vector store.

    Yields:
        Successive string tokens of the LLM response.
    """
    # ── No context found ──────────────────────────────────────────────────────
    if not chunks:
        yield (
            "⚠️ **No relevant information found.**\n\n"
            "The uploaded documents do not appear to contain information related "
            "to your question. Please try:\n"
            "- Rephrasing your question\n"
            "- Uploading a document that covers this topic\n"
            "- Checking that the document was processed successfully"
        )
        return

    context_block = _build_context_block(chunks)
    user_message = (
        f"Context passages from the uploaded documents:\n{context_block}\n\n"
        f"Question: {query}\n\n"
        f"Please answer the question based solely on the context above."
    )

    # ── Demo mode (no API key) ────────────────────────────────────────────────
    if not config.LLM_AVAILABLE:
        yield _demo_response(query, chunks)
        return

    # ── Groq LLM streaming ────────────────────────────────────────────────────
    try:
        from groq import Groq
        groq_client = Groq(api_key=config.GROQ_API_KEY)

        stream = groq_client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,          # Low temperature for factual, grounded answers
            max_tokens=1024,
            stream=True,
        )

        for chunk_event in stream:
            delta = chunk_event.choices[0].delta.content
            if delta:
                yield delta

    except Exception as exc:
        logger.error("Groq API error: %s", exc)
        yield (
            f"❌ **LLM Error:** {exc}\n\n"
            "Please check your GROQ_API_KEY in the .env file and try again."
        )


def _demo_response(query: str, chunks: List[Dict[str, Any]]) -> str:
    """
    Generate a demo response when no LLM API key is configured.
    Shows the retrieved chunks so the user can verify retrieval is working.
    """
    sources = list({c["source"] for c in chunks})
    top_chunk = chunks[0]["text"][:400] + "..." if len(chunks[0]["text"]) > 400 else chunks[0]["text"]

    return (
        f"🔑 **Demo Mode — LLM not configured**\n\n"
        f"Retrieval is working correctly! Found **{len(chunks)} relevant chunks** "
        f"from: *{', '.join(sources)}*\n\n"
        f"**Most relevant passage (relevance: {chunks[0]['score']:.2f}):**\n"
        f"> {top_chunk}\n\n"
        f"---\n"
        f"To enable full AI-generated answers:\n"
        f"1. Get a free API key at [console.groq.com](https://console.groq.com)\n"
        f"2. Add `GROQ_API_KEY=your_key` to the `.env` file\n"
        f"3. Restart the app"
    )


# ── Full RAG pipeline (convenience wrapper) ───────────────────────────────────

def answer(
    query: str,
    vector_store: VectorStore,
    top_k: int = config.TOP_K_RESULTS,
    doc_id: Optional[int] = None,
    source_filter: Optional[str] = None,
) -> tuple[Generator[str, None, None], List[Dict[str, Any]]]:
    """
    End-to-end RAG: retrieve relevant chunks, then stream the generated answer.

    Args:
        query:         User's question.
        vector_store:  Connected VectorStore.
        top_k:         Number of chunks to retrieve.
        doc_id:        Optionally restrict retrieval to one document by ID.
        source_filter: Optionally restrict retrieval to one source file (legacy).

    Returns:
        (stream_generator, retrieved_chunks)
        - stream_generator: yields answer tokens one by one
        - retrieved_chunks: the raw chunks used as context (for displaying sources)
    """
    chunks = retrieve(query, vector_store, top_k=top_k, doc_id=doc_id, source_filter=source_filter)
    stream = generate_answer(query, chunks)
    return stream, chunks
