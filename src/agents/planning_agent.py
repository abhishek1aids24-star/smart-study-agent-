"""Agent 1: Planning Agent.

Inspects the indexed syllabus and lecture notes via RAG, identifies target study topics,
detects missing/uncovered topics, and constructs a cited study plan passed to the Tutor Agent.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from src.llm_provider import LLMProvider
from src.models import AgentTraceEvent, DocumentChunk, StudyPlan, StudySession
from src.rag.retriever import HybridRAGIndex, content_tokens


def _extract_candidate_subrequests(user_request: str) -> List[str]:
    """Split compound requests like 'A* search and Quantum Computing' into topic probes."""
    cleaned = re.sub(
        r"(?i)\b(create|build|generate|make|give me|prepare|write|please|a|an|the|"
        r"study plan|study guide|topic summaries|summaries|summary|quiz|quizzes|"
        r"learning package|exam prep|review|for|on|about|covering|from|my|notes|syllabus)\b",
        " ",
        user_request,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
    if not cleaned:
        return []

    parts = [p.strip(" ,.;:-") for p in re.split(r"\s*(?:,|;|\band\b|\bvs\.?\b|\+)\s*", cleaned, flags=re.I)]
    parts = [p for p in parts if len(p) >= 2]
    return parts if parts else [cleaned]


def _extract_syllabus_units(syllabus_chunks: List[DocumentChunk]) -> List[Tuple[str, str, str]]:
    """Parse (unit_title, unit_details, citation) triples from syllabus chunks."""
    units: List[Tuple[str, str, str]] = []
    seen: Set[str] = set()
    for ch in syllabus_chunks:
        matches = re.findall(
            r"(Unit\s+\d+\s*[\-:]\s*[^(\n.]{4,75})(?:\([^)]*\))?\s*[:\-]?\s*([^\n]+)?",
            ch.text,
        )
        for title, desc in matches:
            clean_title = re.sub(r"\s+", " ", title).strip(" :-")
            key = clean_title.lower()
            if key not in seen:
                seen.add(key)
                units.append((clean_title, (desc or "").strip(), ch.citation))
    return units


def run_planning_agent(
    user_request: str,
    rag: HybridRAGIndex,
    llm: LLMProvider,
    difficulty: str = "Intermediate",
    min_evidence_score: float = 0.14,
    excluded_docs: Optional[Set[str]] = None,
    step_counter: int = 1,
) -> Tuple[StudyPlan, List[AgentTraceEvent]]:
    """Execute the Planning Agent and return (StudyPlan, trace_events)."""
    syllabus_chunks = rag.retrieve_syllabus(exclude_docs=excluded_docs)
    syllabus_units = _extract_syllabus_units(syllabus_chunks)
    syllabus_citations = sorted({c.citation for c in syllabus_chunks})

    # Check if user asked for full course / all units or specific topics
    req_lower = user_request.lower()
    wants_full_course = any(
        phrase in req_lower
        for phrase in ["all units", "full syllabus", "entire syllabus", "whole course", "complete course", "all topics"]
    )

    identified_topics: List[str] = []
    missing_topics: List[str] = []
    topic_citations_map: Dict[str, List[str]] = {}
    topic_objectives_map: Dict[str, List[str]] = {}

    if wants_full_course and syllabus_units:
        for title, desc, cit in syllabus_units:
            hits = rag.retrieve(title, top_k=4, min_score=min_evidence_score, exclude_docs=excluded_docs)
            if hits:
                identified_topics.append(title)
                topic_citations_map[title] = list(dict.fromkeys([cit] + [h.citation for h in hits[:2]]))
                topic_objectives_map[title] = [
                    f"Master core concepts covered under {title}.",
                    desc[:140] if desc else "Review definitions, worked examples, and key formulas from course notes.",
                ]
            else:
                missing_topics.append(title)
    else:
        probes = _extract_candidate_subrequests(user_request)
        if not probes:
            probes = [user_request]

        # Test each requested topic probe against the RAG index
        matched_sections: Set[str] = set()
        for probe in probes:
            hits = rag.retrieve(probe, top_k=5, min_score=min_evidence_score, exclude_docs=excluded_docs)
            # Also try matching directly against syllabus units
            matched_unit = None
            p_tokens = content_tokens(probe)
            for u_title, u_desc, u_cit in syllabus_units:
                u_tokens = content_tokens(f"{u_title} {u_desc}")
                if p_tokens and len(p_tokens & u_tokens) >= max(1, min(2, len(p_tokens))):
                    matched_unit = (u_title, u_desc, u_cit)
                    break

            if not hits:
                missing_topics.append(probe.title() if probe.islower() else probe)
                continue

            # Ensure the probe itself isn't an out-of-corpus topic matched weakly via boilerplate
            top_hit = hits[0]
            best_overlap = len(p_tokens & content_tokens(f"{top_hit.chunk.section} {top_hit.chunk.text}"))
            if p_tokens and best_overlap == 0 and top_hit.score < 0.25:
                missing_topics.append(probe.title() if probe.islower() else probe)
                continue

            if matched_unit and matched_unit[0] not in matched_sections:
                label = matched_unit[0]
                matched_sections.add(label)
                identified_topics.append(label)
                cits = list(dict.fromkeys([matched_unit[2]] + [h.citation for h in hits[:3]]))
                topic_citations_map[label] = cits
                topic_objectives_map[label] = [
                    f"Review {probe} with grounded source definitions and formal rules.",
                    f"Apply concepts from {label} to exam-style quiz problems.",
                ]
            else:
                # Derive topic label cleanly from user probe + top retrieved section
                label = probe.strip()
                if len(label) < 4:
                    label = top_hit.chunk.section
                if label.lower() not in {t.lower() for t in identified_topics}:
                    identified_topics.append(label)
                    topic_citations_map[label] = list(dict.fromkeys(h.citation for h in hits[:3]))
                    topic_objectives_map[label] = [
                        f"Understand key principles of {label} as documented in uploaded notes.",
                        f"Verify formulas, rules, and worked examples cited in {top_hit.chunk.doc_name}.",
                    ]

        # If a compound request had multiple fragments that were actually one phrase (e.g. "Unit 3 exam weightage"),
        # avoid false missing_topics if full-query retrieval clearly covers the whole request
        if missing_topics and not identified_topics:
            full_hits = rag.retrieve(user_request, top_k=5, min_score=min_evidence_score, exclude_docs=excluded_docs)
            if full_hits and full_hits[0].score >= 0.24:
                req_tokens = content_tokens(user_request)
                hit_tokens = content_tokens(f"{full_hits[0].chunk.section} {full_hits[0].chunk.text}")
                if len(req_tokens & hit_tokens) >= 2:
                    label = full_hits[0].chunk.section
                    identified_topics = [label]
                    missing_topics = []
                    topic_citations_map[label] = list(dict.fromkeys(h.citation for h in full_hits[:3]))
                    topic_objectives_map[label] = [
                        f"Examine evidence in {full_hits[0].chunk.section}.",
                        "Verify official definitions and rules against all indexed documents.",
                    ]

    # Build ordered study sessions
    sessions: List[StudySession] = []
    base_duration = {"Beginner": 45, "Intermediate": 35, "Advanced": 25}.get(difficulty, 35)
    for idx, topic in enumerate(identified_topics, start=1):
        prereqs = [identified_topics[idx - 2]] if idx > 1 else ["Course prerequisites (Data Structures & Discrete Math)"]
        sessions.append(
            StudySession(
                step=idx,
                topic=topic,
                duration_minutes=base_duration,
                prerequisites=prereqs,
                objectives=topic_objectives_map.get(topic, [f"Study {topic} using grounded course notes."]),
                citations=topic_citations_map.get(topic, syllabus_citations[:1]),
            )
        )

    # Optional LLM refinement of study objectives while strictly preserving retrieved topics & citations
    if llm.is_live_llm and sessions:
        prompt = (
            f"User request: {user_request}\nDifficulty: {difficulty}\n"
            f"Topics identified from indexed documents: {identified_topics}\n"
            f"Available syllabus citations: {syllabus_citations}\n"
            "Return JSON with key `plan_title` (string) and `objectives_by_topic` (dict mapping each exact topic name to a list of 2 concise, syllabus-aligned learning objectives). Do NOT invent new topics."
        )
        llm_out = llm.generate_json(
            system_prompt="You are a curriculum Planning Agent. Only organize topics already verified in the indexed syllabus/notes.",
            user_prompt=prompt,
        )
        if llm_out:
            plan_title = str(llm_out.get("plan_title") or f"Personalized Study Plan: {', '.join(identified_topics[:2])}")
            obj_map = llm_out.get("objectives_by_topic") or {}
            for s in sessions:
                if s.topic in obj_map and isinstance(obj_map[s.topic], list) and obj_map[s.topic]:
                    s.objectives = [str(o) for o in obj_map[s.topic][:3]]
        else:
            plan_title = f"Personalized Study Plan: {', '.join(identified_topics[:2])}"
    else:
        if identified_topics:
            plan_title = f"Personalized Study Plan: {', '.join(identified_topics[:3])}"
        else:
            plan_title = f"Study Plan Escalation: Uncovered Request ({user_request[:60]})"

    plan = StudyPlan(
        plan_title=plan_title,
        target_difficulty=difficulty,
        identified_topics=identified_topics,
        sessions=sessions,
        missing_topics=missing_topics,
        syllabus_citations=syllabus_citations[:4],
    )

    trace = [
        AgentTraceEvent(
            step=step_counter,
            agent="Planning Agent",
            action="Identify Topics & Build Cited Study Plan",
            status="warning" if missing_topics else "completed",
            details=(
                f"Identified {len(identified_topics)} evidence-backed topic(s)"
                + (f" and flagged {len(missing_topics)} uncovered topic(s): {missing_topics}." if missing_topics else ".")
            ),
            data_passed={
                "identified_topics": identified_topics,
                "missing_topics": missing_topics,
                "sessions_planned": len(sessions),
                "syllabus_citations": syllabus_citations[:3],
            },
        )
    ]
    return plan, trace
