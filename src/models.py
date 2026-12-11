"""Structured data models passed across RAG and multi-agent nodes."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Single indexed passage with full document, page, and section provenance."""

    chunk_id: str
    doc_name: str
    doc_type: str = "notes"  # "syllabus" | "notes" | "errata"
    page: int
    section: str
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_name} | Page {self.page}, {self.section}]"


class RetrievedPassage(BaseModel):
    """Ranked retrieval hit returned by the RAG engine."""

    chunk: DocumentChunk
    score: float
    lexical_score: float = 0.0
    bm25_score: float = 0.0
    semantic_score: float = 0.0

    @property
    def citation(self) -> str:
        return self.chunk.citation


class ContradictionFinding(BaseModel):
    """Detected factual contradiction between two indexed passages."""

    topic: str
    summary: str
    source_a_citation: str
    source_a_excerpt: str
    source_b_citation: str
    source_b_excerpt: str
    conflict_type: str = "factual_conflict"


class StudySession(BaseModel):
    """Single ordered session in the Planning Agent's study plan."""

    step: int
    topic: str
    duration_minutes: int
    prerequisites: List[str] = Field(default_factory=list)
    objectives: List[str] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)


class StudyPlan(BaseModel):
    """Structured plan created by the Planning Agent."""

    plan_title: str
    target_difficulty: str
    identified_topics: List[str] = Field(default_factory=list)
    sessions: List[StudySession] = Field(default_factory=list)
    missing_topics: List[str] = Field(default_factory=list)
    syllabus_citations: List[str] = Field(default_factory=list)


class TopicSummary(BaseModel):
    """Evidence-grounded summary produced by the Tutor Agent."""

    summary_id: str
    topic: str
    overview: str
    key_points: List[str] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)
    supporting_quotes: List[str] = Field(default_factory=list)


class QuizQuestion(BaseModel):
    """Evidence-grounded quiz item produced by the Tutor Agent."""

    question_id: str
    topic: str
    question_type: str = "MCQ"  # "MCQ" | "Short Answer"
    difficulty: str = "Intermediate"
    question: str
    options: List[str] = Field(default_factory=list)
    correct_answer: str
    explanation: str
    citations: List[str] = Field(default_factory=list)


class AuditIssue(BaseModel):
    """Specific grounding, citation, or conflict defect caught by the Assessment Agent."""

    item_id: str
    issue_type: str  # "missing_citation" | "invalid_citation" | "unsupported_claim" | "contradiction" | "missing_evidence"
    severity: str = "high"  # "high" | "medium"
    description: str
    suggested_fix: str
    citations: List[str] = Field(default_factory=list)


class AssessmentReport(BaseModel):
    """Structured audit report produced by the Assessment Agent."""

    status: str  # "NEEDS_REVISION" | "ESCALATE_HUMAN" | "APPROVED_FOR_TEACHER"
    grounding_score: float
    total_items_checked: int
    verified_items: int
    flagged_issues: List[AuditIssue] = Field(default_factory=list)
    contradictions: List[ContradictionFinding] = Field(default_factory=list)
    missing_topics: List[str] = Field(default_factory=list)
    escalation_reasons: List[str] = Field(default_factory=list)
    feedback_for_tutor: str = ""


class AgentTraceEvent(BaseModel):
    """Auditable handoff log entry recording inter-agent communication."""

    step: int
    agent: str
    action: str
    status: str
    details: str
    data_passed: Dict[str, Any] = Field(default_factory=dict)
