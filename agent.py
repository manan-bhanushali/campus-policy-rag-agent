"""Grounded Campus FAQ Agent using pypdf, TF-IDF cosine retrieval, and Gemini."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence

import numpy as np
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from shared.llm_client import LLMClient, get_llm_client

DOCS_DIR = Path(__file__).resolve().parent / "docs"
CHUNK_SIZE = 450
CHUNK_OVERLAP = 150
SIMILARITY_THRESHOLD = 0.18
TOP_K = 3
REFUSAL_ANSWER = (
    "I don't know. That information is not covered in the official campus policy documents."
)

STRICT_SYSTEM_PROMPT = """You are the official Campus Policy & Academic FAQ Assistant for Apex Institute of Technology (AIT).

CRITICAL GROUNDING RULES:
1. You MUST answer ONLY using facts explicitly stated in the provided policy excerpts.
2. NEVER use outside knowledge, common sense, assumptions, or general university policies.
3. If the provided excerpts do not directly and completely answer the question (for example, queries about cafeteria menus, hostel curfews, bus passes, weather, sports bookings, library hours, or any topic not covered in the excerpts), you MUST refuse:
   - Set refused = true
   - Set answer = "I don't know. That information is not covered in the official campus policy documents."
   - Set cited_source = "None"
   - Set matched_excerpt = ""
4. When the answer IS supported by the excerpts:
   - Set refused = false
   - Provide a clear, concise, accurate answer grounded strictly in the excerpts.
   - Set cited_source to the exact source file and page number(s) from the excerpts (e.g., "Campus_Policy_Handbook.pdf, Page 1").
   - Set matched_excerpt to a verbatim quote from the most relevant excerpt supporting your answer.
"""


class AgentResponse(BaseModel):
    """Structured response returned by the Campus FAQ Agent."""

    answer: str = Field(..., description="Grounded policy answer or canonical refusal message.")
    cited_source: str = Field(
        ..., description="Source PDF filename and page number, or 'None' if refused."
    )
    refused: bool = Field(..., description="True if the query is out of scope or unsupported.")
    similarity_score: float = Field(
        ..., description="Highest TF-IDF cosine similarity score across policy chunks."
    )
    matched_excerpt: str = Field(
        ..., description="Verbatim excerpt from the best matching policy chunk, or '' if refused."
    )


class _LLMDecision(BaseModel):
    """Schema requested from the LLM before deterministic score/citation normalization."""

    answer: str
    cited_source: str
    refused: bool
    matched_excerpt: str


@dataclass(frozen=True)
class PolicyChunk:
    """A 450-character overlapping chunk tagged with source PDF and 1-based page number."""

    source_file: str
    page_num: int
    text: str


def list_loaded_pdfs(docs_dir: Path | str = DOCS_DIR) -> list[str]:
    """Return sorted PDF filenames present in the docs directory."""
    directory = Path(docs_dir)
    if not directory.exists():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_and_chunk_pdfs(
    docs_dir: Path | str = DOCS_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[list[str], list[PolicyChunk]]:
    """Load all PDFs from docs_dir via pypdf and split each page into overlapping chunks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    directory = Path(docs_dir)
    pdf_files = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    ) if directory.exists() else []

    if not pdf_files:
        raise FileNotFoundError(f"No PDF documents found in '{directory}'.")

    loaded_names: list[str] = []
    chunks: list[PolicyChunk] = []
    step = chunk_size - chunk_overlap

    for pdf_path in pdf_files:
        loaded_names.append(pdf_path.name)
        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            clean_text = _normalize_whitespace(raw_text)
            if not clean_text:
                continue
            start = 0
            text_len = len(clean_text)
            while start < text_len:
                end = min(start + chunk_size, text_len)
                chunk_text = clean_text[start:end].strip()
                if chunk_text:
                    chunks.append(
                        PolicyChunk(
                            source_file=pdf_path.name,
                            page_num=page_idx,
                            text=chunk_text,
                        )
                    )
                if end == text_len:
                    break
                start += step

    if not chunks:
        raise ValueError(f"Loaded PDFs in '{directory}' yielded no extractable text.")

    return loaded_names, chunks


class CampusFAQAgent:
    """TF-IDF grounded retrieval and strict-refusal Campus Policy FAQ agent."""

    def __init__(
        self,
        docs_dir: Path | str = DOCS_DIR,
        threshold: float = SIMILARITY_THRESHOLD,
        top_k: int = TOP_K,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.threshold = threshold
        self.top_k = top_k
        self._llm_client = llm_client
        self.loaded_pdfs, self.chunks = load_and_chunk_pdfs(self.docs_dir)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    @property
    def llm_client(self) -> LLMClient:
        if self._llm_client is None:
            self._llm_client = get_llm_client()
        return self._llm_client

    def retrieve(self, question: str) -> list[tuple[PolicyChunk, float]]:
        """Return top_k (chunk, cosine_similarity) pairs sorted descending."""
        clean_q = _normalize_whitespace(question)
        if not clean_q:
            return []
        q_vec = self.vectorizer.transform([clean_q])
        scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        top_indices = np.argsort(scores)[::-1][: self.top_k]
        return [(self.chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]

    @staticmethod
    def _build_prompt(question: str, retrieved: Sequence[tuple[PolicyChunk, float]]) -> str:
        context_blocks = []
        for rank, (chunk, score) in enumerate(retrieved, start=1):
            context_blocks.append(
                f"[Excerpt {rank} | Source: {chunk.source_file} | Page {chunk.page_num} | "
                f"Similarity: {score:.4f}]\n{chunk.text}"
            )
        joined_context = "\n\n".join(context_blocks)
        return (
            f"POLICY EXCERPTS:\n{joined_context}\n\n"
            f"STUDENT QUESTION:\n{question.strip()}\n\n"
            "Respond strictly based on the policy excerpts above."
        )

    def answer_question(self, question: str) -> AgentResponse:
        """Answer a campus policy question with hard similarity guardrail and LLM grounding."""
        retrieved = self.retrieve(question)
        if not retrieved:
            return AgentResponse(
                answer=REFUSAL_ANSWER,
                cited_source="None",
                refused=True,
                similarity_score=0.0,
                matched_excerpt="",
            )

        top_chunk, top_score = retrieved[0]
        rounded_score = round(top_score, 4)

        # Hard Refusal Guardrail: do not invoke LLM if highest similarity < threshold
        if top_score < self.threshold:
            return AgentResponse(
                answer=REFUSAL_ANSWER,
                cited_source="None",
                refused=True,
                similarity_score=rounded_score,
                matched_excerpt="",
            )

        prompt = self._build_prompt(question, retrieved)
        decision = self.llm_client.generate_structured(
            prompt=prompt,
            response_schema=_LLMDecision,
            system_instruction=STRICT_SYSTEM_PROMPT,
            temperature=0.0,
        )

        if decision.refused:
            return AgentResponse(
                answer=REFUSAL_ANSWER,
                cited_source="None",
                refused=True,
                similarity_score=rounded_score,
                matched_excerpt="",
            )

        cited_source = decision.cited_source.strip()
        if not cited_source or cited_source.lower() == "none":
            cited_source = f"{top_chunk.source_file}, Page {top_chunk.page_num}"

        matched_excerpt = decision.matched_excerpt.strip() or top_chunk.text

        return AgentResponse(
            answer=decision.answer.strip(),
            cited_source=cited_source,
            refused=False,
            similarity_score=rounded_score,
            matched_excerpt=matched_excerpt,
        )


def answer_question(question: str, threshold: float = SIMILARITY_THRESHOLD) -> AgentResponse:
    """Convenience function to answer a single question using default agent settings."""
    agent = CampusFAQAgent(threshold=threshold)
    return agent.answer_question(question)
