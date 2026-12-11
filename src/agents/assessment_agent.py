"""Agent 3: Assessment Agent (Factual Auditor & Escalation Reviewer).

Independently checks every generated summary and quiz question against its cited
RAG source chunks, catches unsupported or hallucinated claims, loops revisions back
to the Tutor Agent, and escalates missing or contradictory evidence to Teacher Review.
"""

from __future__ import annotations

import re
from typing import List, Set, Tuple

from src.llm_provider import LLMProvider
from src.models import (
    AgentTraceEvent,
    AssessmentReport,
    AuditIssue,
    ContradictionFinding,
    QuizQuestion,
    RetrievedPassage,
    StudyPlan,
    TopicSummary,
)
from src.rag.retriever import HybridRAGIndex, content_tokens


def _extract_numeric_tokens(text: str) -> Set[str]:
    """Extract percentages, complexity notations, and significant standalone numbers."""
    nums = set(re.findall(r"\b\d+(?:\.\d+)?%?", text))
    big_o = set(re.findall(r"o\([^)]{1,18}\)", text.lower()))
    return nums | big_o


def _grounding_overlap(claim_text: str, source_text: str) -> float:
    c_toks = content_tokens(claim_text)
    s_toks = content_tokens(source_text)
    if not c_toks:
        return 0.0
    return len(c_toks & s_toks) / len(c_toks)


def run_assessment_agent(
    study_plan: StudyPlan,
    summaries: List[TopicSummary],
    quiz_questions: List[QuizQuestion],
    retrieved_evidence: List[RetrievedPassage],
    detected_contradictions: List[ContradictionFinding],
    rag: HybridRAGIndex,
    llm: LLMProvider,
    revision_count: int = 0,
    max_revisions: int = 2,
    min_grounding_overlap: float = 0.22,
    step_counter: int = 3,
) -> Tuple[AssessmentReport, List[AgentTraceEvent]]:
    """Audit summaries & quiz items against retrieved RAG evidence and decide routing."""
    issues: List[AuditIssue] = []
    escalation_reasons: List[str] = []

    total_checked = len(summaries) + len(quiz_questions)
    verified_count = 0

    # 1. Check Missing Evidence from Planning Agent
    if study_plan.missing_topics:
        msg = (
            f"Requested topic(s) not covered by indexed syllabus or lecture notes: "
            f"{', '.join(study_plan.missing_topics)}. System refuses to fabricate content."
        )
        escalation_reasons.append(msg)
        issues.append(
            AuditIssue(
                item_id="MISSING_EVIDENCE",
                issue_type="missing_evidence",
                severity="high",
                description=msg,
                suggested_fix="Upload lecture notes or syllabus sections covering these topics, or let the Teacher provide guidance.",
                citations=[],
            )
        )

    # 2. Check Cross-Document Contradictions
    for idx, cf in enumerate(detected_contradictions, start=1):
        msg = (
            f"Contradictory evidence on '{cf.topic}': {cf.summary} "
            f"Conflicting sources: {cf.source_a_citation} vs {cf.source_b_citation}."
        )
        escalation_reasons.append(msg)
        issues.append(
            AuditIssue(
                item_id=f"CONFLICT-{idx}",
                issue_type="contradiction",
                severity="high",
                description=msg,
                suggested_fix="Escalate to Teacher Review to confirm which source document is authoritative before publishing.",
                citations=[cf.source_a_citation, cf.source_b_citation],
            )
        )

    # 3. Audit every TopicSummary against its cited passages
    fixable_issues: List[AuditIssue] = []
    for s in summaries:
        if not s.citations:
            iss = AuditIssue(
                item_id=s.summary_id,
                issue_type="missing_citation",
                severity="high",
                description=f"Summary '{s.topic}' has no document/page/section citations.",
                suggested_fix="Attach verified [Document | Page X, Section Y] citations from retrieved passages.",
            )
            issues.append(iss)
            fixable_issues.append(iss)
            continue

        valid_chunks = [rag.get_chunk_by_citation(c) for c in s.citations]
        if any(ch is None for ch in valid_chunks):
            bad_cits = [c for c, ch in zip(s.citations, valid_chunks) if ch is None]
            iss = AuditIssue(
                item_id=s.summary_id,
                issue_type="invalid_citation",
                severity="high",
                description=f"Summary '{s.topic}' references non-existent citation(s): {bad_cits}.",
                suggested_fix="Replace fabricated citations with real indexed chunks from the RAG store.",
                citations=bad_cits,
            )
            issues.append(iss)
            fixable_issues.append(iss)
            continue

        combined_source = " ".join(ch.text for ch in valid_chunks if ch is not None)
        overlap = _grounding_overlap(s.overview, combined_source)
        if overlap < min_grounding_overlap:
            iss = AuditIssue(
                item_id=s.summary_id,
                issue_type="unsupported_claim",
                severity="high",
                description=f"Summary '{s.topic}' has low lexical grounding ({overlap:.2f}) against cited evidence.",
                suggested_fix="Rewrite summary strictly using facts present in the cited source passages.",
                citations=s.citations,
            )
            issues.append(iss)
            fixable_issues.append(iss)
        else:
            verified_count += 1

    # 4. Audit every QuizQuestion against its cited passages
    for q in quiz_questions:
        if not q.citations:
            iss = AuditIssue(
                item_id=q.question_id,
                issue_type="missing_citation",
                severity="high",
                description=f"Quiz item {q.question_id} lacks source citations.",
                suggested_fix="Cite the exact document, page, and section supporting the correct answer.",
            )
            issues.append(iss)
            fixable_issues.append(iss)
            continue

        valid_chunks = [rag.get_chunk_by_citation(c) for c in q.citations]
        if any(ch is None for ch in valid_chunks):
            bad_cits = [c for c, ch in zip(q.citations, valid_chunks) if ch is None]
            iss = AuditIssue(
                item_id=q.question_id,
                issue_type="invalid_citation",
                severity="high",
                description=(
                    f"Quiz item {q.question_id} cites a fabricated or unindexed source {bad_cits} "
                    f"for answer '{q.correct_answer[:80]}'."
                ),
                suggested_fix="Remove the unsupported question and regenerate strictly from indexed RAG passages.",
                citations=bad_cits,
            )
            issues.append(iss)
            fixable_issues.append(iss)
            continue

        combined_source = " ".join(ch.text for ch in valid_chunks if ch is not None)
        answer_claim = f"{q.correct_answer} {q.explanation}"
        overlap = _grounding_overlap(answer_claim, combined_source)

        # Check for hallucinated Big-O complexity or fabricated numeric claims not in source
        claim_nums = _extract_numeric_tokens(q.correct_answer)
        source_nums = _extract_numeric_tokens(combined_source)
        ungrounded_nums = {
            n for n in claim_nums
            if n not in source_nums and not re.fullmatch(r"[1-4]", n)
        }

        if overlap < min_grounding_overlap or ungrounded_nums:
            detail_extra = (
                f" Contains ungrounded numerical/complexity claim(s) {sorted(ungrounded_nums)} not present in cited passage."
                if ungrounded_nums
                else f" Grounding overlap ({overlap:.2f}) fell below threshold ({min_grounding_overlap:.2f})."
            )
            iss = AuditIssue(
                item_id=q.question_id,
                issue_type="unsupported_claim",
                severity="high",
                description=f"Quiz item {q.question_id} is not supported by its cited evidence.{detail_extra}",
                suggested_fix="Correct or replace this quiz item so both answer and explanation match the cited source verbatim.",
                citations=q.citations,
            )
            issues.append(iss)
            fixable_issues.append(iss)
        else:
            verified_count += 1

    # Optional LLM semantic entailment check when a live LLM is enabled and deterministic checks passed
    if llm.is_live_llm and not fixable_issues and quiz_questions and retrieved_evidence:
        evidence_preview = "\n".join(f"{p.citation}: {p.chunk.text}" for p in retrieved_evidence[:5])
        quiz_preview = "\n".join(
            f"{q.question_id}: Q={q.question} | Ans={q.correct_answer} | Cits={q.citations}"
            for q in quiz_questions
        )
        llm_audit = llm.generate_json(
            system_prompt=(
                "You are an Assessment Reviewer auditing quiz questions strictly against retrieved source passages. "
                "Flag any question whose correct answer contradicts or goes beyond the provided passages."
            ),
            user_prompt=(
                f"SOURCES:\n{evidence_preview}\n\nQUIZ ITEMS:\n{quiz_preview}\n\n"
                'Return JSON: {"unsupported_ids": ["Q1"], "reasons": {"Q1": "why unsupported"}}. '
                "Return empty list if all items are grounded."
            ),
            temperature=0.0,
        )
        if llm_audit and isinstance(llm_audit.get("unsupported_ids"), list):
            reasons_map = llm_audit.get("reasons") or {}
            for bad_id in llm_audit["unsupported_ids"]:
                iss = AuditIssue(
                    item_id=str(bad_id),
                    issue_type="unsupported_claim",
                    severity="high",
                    description=f"LLM Semantic Audit flagged {bad_id}: {reasons_map.get(bad_id, 'Unsupported by source text.')}",
                    suggested_fix="Revise question and answer key to strictly align with retrieved source passages.",
                )
                issues.append(iss)
                fixable_issues.append(iss)
                verified_count = max(0, verified_count - 1)

    grounding_score = round(verified_count / max(total_checked, 1), 3) if total_checked > 0 else 0.0

    # Determine routing decision
    feedback_lines: List[str] = []
    if fixable_issues and revision_count < max_revisions:
        status = "NEEDS_REVISION"
        for iss in fixable_issues:
            feedback_lines.append(f"- [{iss.item_id}] ({iss.issue_type}): {iss.description} Fix: {iss.suggested_fix}")
        feedback_text = "\n".join(feedback_lines)
        trace_status = "revision_requested"
        trace_details = (
            f"Caught {len(fixable_issues)} unsupported/invalid item(s) on pass #{revision_count + 1} "
            f"(grounding score {grounding_score:.0%}). Routing back to Tutor Agent for grounded revision."
        )
    elif escalation_reasons or fixable_issues:
        status = "ESCALATE_HUMAN"
        if fixable_issues:
            escalation_reasons.append(
                f"{len(fixable_issues)} grounding issue(s) remained unresolved after {revision_count} revision cycle(s)."
            )
        feedback_text = "\n".join(escalation_reasons)
        trace_status = "escalated"
        trace_details = (
            f"Escalating to Teacher / Human Review: {len(escalation_reasons)} limitation(s)/conflict(s) detected. "
            "No unsupported facts will be published automatically."
        )
    else:
        status = "APPROVED_FOR_TEACHER"
        feedback_text = "All summaries and quiz items passed citation existence and evidence grounding verification."
        trace_status = "completed"
        trace_details = (
            f"Verified {verified_count}/{total_checked} items against RAG source citations "
            f"(grounding score {grounding_score:.0%}). Forwarding package to Teacher Approval Gate."
        )

    report = AssessmentReport(
        status=status,
        grounding_score=grounding_score,
        total_items_checked=total_checked,
        verified_items=verified_count,
        flagged_issues=issues,
        contradictions=detected_contradictions,
        missing_topics=study_plan.missing_topics,
        escalation_reasons=escalation_reasons,
        feedback_for_tutor=feedback_text,
    )

    trace = [
        AgentTraceEvent(
            step=step_counter,
            agent="Assessment Agent",
            action=f"Audit Citations & Grounding (Pass #{revision_count + 1})",
            status=trace_status,
            details=trace_details,
            data_passed={
                "verdict": status,
                "grounding_score": grounding_score,
                "verified_items": f"{verified_count}/{total_checked}",
                "flagged_issues": len(issues),
                "contradictions": len(detected_contradictions),
                "missing_topics": len(study_plan.missing_topics),
            },
        )
    ]
    return report, trace
