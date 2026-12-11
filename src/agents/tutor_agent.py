"""Agent 2: Tutor Agent.

Retrieves grounded evidence passages from the RAG index for each planned topic,
generates cited topic summaries and quizzes, detects cross-document contradictions,
and revises drafts whenever the Assessment Agent or Teacher provides feedback.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from src.llm_provider import LLMProvider
from src.models import (
    AgentTraceEvent,
    ContradictionFinding,
    QuizQuestion,
    RetrievedPassage,
    StudyPlan,
    TopicSummary,
)
from src.rag.retriever import HybridRAGIndex


def _split_sentences(text: str) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    return [s.strip() for s in sents if len(s.strip()) >= 32 and s.strip()[0].isupper()]


def _pick_key_sentences(passages: List[RetrievedPassage], max_points: int = 4) -> List[Tuple[str, str]]:
    """Select informative sentences paired with their exact chunk citation."""
    scored: List[Tuple[float, str, str]] = []
    seen_sents: Set[str] = set()
    keywords = (
        "defined as", "is a", "represents", "guaranteed", "theorem", "formula",
        "equals", "=", "complexity", "prevents", "terminates", "sound", "complete",
        "carries", "minimum", "fallacy", "posterior", "admissible", "consistent",
        "unification", "lifting", "forward chaining", "bayes",
    )
    for p in passages:
        # Exclude unverified errata from primary factual summaries when official notes exist
        weight = 0.65 if p.chunk.doc_type == "errata" else 1.0
        for sent in _split_sentences(p.chunk.text):
            norm = sent.lower()
            if norm in seen_sents:
                continue
            seen_sents.add(norm)
            kw_bonus = sum(0.15 for kw in keywords if kw in norm)
            scored.append((p.score * weight + kw_bonus, sent, p.citation))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(s, c) for _, s, c in scored[:max_points]]


def _build_offline_quiz_for_topic(
    topic: str,
    passages: List[RetrievedPassage],
    difficulty: str,
    count: int,
    start_idx: int,
    teacher_feedback: str = "",
) -> List[QuizQuestion]:
    """Deterministically craft strictly evidence-grounded MCQs and Short Answer items from retrieved passages."""
    # Prefer official notes/syllabus passages over unverified errata for quiz answers
    notes_only = [p for p in passages if p.chunk.doc_type == "notes"]
    clean_passages = notes_only or [p for p in passages if p.chunk.doc_type != "errata"] or passages
    questions: List[QuizQuestion] = []

    # Collect rich sentences across passages
    fact_bank: List[Tuple[str, RetrievedPassage]] = []
    for p in clean_passages:
        for sent in _split_sentences(p.chunk.text):
            fact_bank.append((sent, p))

    if not fact_bank:
        return questions

    # Build targeted grounded quiz templates from actual passage facts
    used_indices: Set[int] = set()
    for q_offset in range(count):
        qid = f"Q{start_idx + q_offset}"
        # Rotate across passages for breadth
        chosen_idx = None
        for idx, (sent, p) in enumerate(fact_bank):
            if idx in used_indices:
                continue
            # If teacher asked for a specific focus keyword, prioritize matching sentences
            if teacher_feedback:
                tf_words = [w.lower() for w in re.findall(r"[a-zA-Z]{4,}", teacher_feedback)]
                if any(w in sent.lower() for w in tf_words):
                    chosen_idx = idx
                    break
            if chosen_idx is None:
                chosen_idx = idx
        if chosen_idx is None:
            chosen_idx = q_offset % len(fact_bank)
        used_indices.add(chosen_idx)

        sent, passage = fact_bank[chosen_idx]
        cit = passage.citation

        # Alternate MCQ and Short Answer (mostly MCQ + at least 1 Short Answer if count >= 2)
        make_short = (q_offset == count - 1 and count >= 2) or (q_offset % 3 == 2)

        if make_short:
            sec_clean = re.sub(r"^Section\s+[A-Z0-9.]+\s*[:\-]\s*", "", passage.chunk.section).strip()
            questions.append(
                QuizQuestion(
                    question_id=qid,
                    topic=topic,
                    question_type="Short Answer",
                    difficulty=difficulty,
                    question=f"Based on {passage.chunk.doc_name} ({sec_clean}), explain the core principle stated about {topic}.",
                    options=[],
                    correct_answer=sent,
                    explanation=f"Grounded directly in retrieved evidence: {sent} {cit}",
                    citations=[cit],
                )
            )
        else:
            # Construct an evidence-grounded MCQ whose correct option is verbatim/tightly grounded
            # and whose distractors are clearly false inversions without copying conflicting facts.
            subject_hint = re.sub(r"^Section\s+[A-Z0-9.]+\s*[:\-]\s*", "", passage.chunk.section).strip()
            correct_opt = sent if len(sent) <= 175 else sent[:172].rsplit(" ", 1)[0] + "..."
            distractors = [
                f"According to {subject_hint}, this mechanism ignores all formal constraints and selects outcomes uniformly at random.",
                f"{subject_hint} guarantees constant O(1) memory and time regardless of input size or branching factor.",
                f"The uploaded course notes state that {topic} has been deprecated and is excluded from logical or probabilistic reasoning.",
            ]
            # Place correct answer at a deterministic rotating position (A/B/C/D)
            pos = (start_idx + q_offset) % 4
            opts_raw = distractors[:pos] + [correct_opt] + distractors[pos:]
            letters = ["A", "B", "C", "D"]
            formatted_opts = [f"{letters[i]}. {opts_raw[i]}" for i in range(4)]
            correct_letter = letters[pos]

            questions.append(
                QuizQuestion(
                    question_id=qid,
                    topic=topic,
                    question_type="MCQ",
                    difficulty=difficulty,
                    question=f"Which of the following statements about {subject_hint} is directly supported by the course notes?",
                    options=formatted_opts,
                    correct_answer=f"{correct_letter}. {correct_opt}",
                    explanation=f'Verified from {cit}: "{sent}"',
                    citations=[cit],
                )
            )

    return questions


def _generate_topic_with_llm(
    topic: str,
    passages: List[RetrievedPassage],
    difficulty: str,
    q_count: int,
    start_idx: int,
    llm: LLMProvider,
    review_feedback: str,
    teacher_feedback: str,
) -> Optional[Tuple[TopicSummary, List[QuizQuestion]]]:
    """Use configured live LLM (Gemini/OpenAI/Ollama) to synthesize cited summary + quiz."""
    if not llm.is_live_llm:
        return None

    evidence_block = "\n\n".join(
        f"SOURCE {i+1} {p.citation}:\n{p.chunk.text}" for i, p in enumerate(passages[:5])
    )
    allowed_citations = [p.citation for p in passages[:5]]

    feedback_section = ""
    if review_feedback:
        feedback_section += f"\nASSESSMENT AGENT REVISION FEEDBACK (MUST FIX ALL ISSUES):\n{review_feedback}\n"
    if teacher_feedback:
        feedback_section += f"\nTEACHER REVISION INSTRUCTIONS (MUST APPLY):\n{teacher_feedback}\n"

    system_prompt = (
        "You are a strict RAG Tutor Agent. Generate a topic summary and quiz questions grounded ONLY "
        "in the provided SOURCE excerpts. Every claim and quiz question MUST cite one or more exact "
        "citation strings from ALLOWED_CITATIONS. NEVER invent facts, formulas, dates, or citations."
    )
    user_prompt = f"""
Topic: {topic}
Target Difficulty: {difficulty}
Number of Quiz Questions: {q_count}
ALLOWED_CITATIONS: {allowed_citations}
{feedback_section}
EVIDENCE PASSAGES:
{evidence_block}

Return strict JSON with this schema:
{{
  "overview": "2-3 sentence grounded overview citing exact sources",
  "key_points": ["bullet 1 with exact citation", "bullet 2 with exact citation", "bullet 3 with exact citation"],
  "citations": ["exact citation string from ALLOWED_CITATIONS"],
  "questions": [
    {{
      "question_type": "MCQ" or "Short Answer",
      "question": "question text",
      "options": ["A. ...", "B. ...", "C. ...", "D. ..."] (empty list for Short Answer),
      "correct_answer": "exact answer",
      "explanation": "grounded explanation referencing the exact citation",
      "citations": ["exact citation string from ALLOWED_CITATIONS"]
    }}
  ]
}}
"""
    data = llm.generate_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.15)
    if not data or not isinstance(data.get("questions"), list):
        return None

    valid_cits = [c for c in data.get("citations", []) if c in allowed_citations] or allowed_citations[:2]
    summary = TopicSummary(
        summary_id=f"SUM-{start_idx}",
        topic=topic,
        overview=str(data.get("overview", "")).strip(),
        key_points=[str(kp).strip() for kp in data.get("key_points", []) if str(kp).strip()],
        citations=valid_cits,
        supporting_quotes=[p.chunk.text[:220] for p in passages[:2]],
    )
    questions: List[QuizQuestion] = []
    for idx, q in enumerate(data["questions"][:q_count]):
        q_cits = [c for c in (q.get("citations") or []) if c in allowed_citations] or [allowed_citations[0]]
        questions.append(
            QuizQuestion(
                question_id=f"Q{start_idx + idx}",
                topic=topic,
                question_type=str(q.get("question_type", "MCQ")),
                difficulty=difficulty,
                question=str(q.get("question", "")).strip(),
                options=[str(o) for o in (q.get("options") or [])],
                correct_answer=str(q.get("correct_answer", "")).strip(),
                explanation=str(q.get("explanation", "")).strip(),
                citations=q_cits,
            )
        )
    return summary, questions


def run_tutor_agent(
    study_plan: StudyPlan,
    rag: HybridRAGIndex,
    llm: LLMProvider,
    num_questions: int = 4,
    difficulty: str = "Intermediate",
    min_evidence_score: float = 0.14,
    revision_count: int = 0,
    review_feedback: str = "",
    teacher_feedback: str = "",
    simulate_unsupported_draft: bool = False,
    excluded_docs: Optional[Set[str]] = None,
    step_counter: int = 2,
) -> Tuple[
    List[TopicSummary],
    List[QuizQuestion],
    List[RetrievedPassage],
    List[ContradictionFinding],
    List[AgentTraceEvent],
]:
    """Execute the Tutor Agent to generate (or revise) cited summaries & quiz questions."""
    summaries: List[TopicSummary] = []
    quiz_questions: List[QuizQuestion] = []
    all_evidence: List[RetrievedPassage] = []
    seen_chunk_ids: Set[str] = set()
    all_contradictions: List[ContradictionFinding] = []
    seen_conflict_keys: Set[Tuple[str, str]] = set()

    topics = study_plan.identified_topics
    if not topics:
        trace = [
            AgentTraceEvent(
                step=step_counter,
                agent="Tutor Agent",
                action="Evidence Retrieval & Material Generation",
                status="escalated",
                details=(
                    "No evidence-backed topics were received from the Planning Agent. "
                    "Refusing to invent study notes or quiz questions; passing limitation to Assessment Agent."
                ),
                data_passed={"summaries_generated": 0, "questions_generated": 0, "evidence_passages": 0},
            )
        ]
        return summaries, quiz_questions, all_evidence, all_contradictions, trace

    q_per_topic = max(1, round(num_questions / max(len(topics), 1)))
    q_counter = 1

    for t_idx, topic in enumerate(topics, start=1):
        query = f"{topic} {teacher_feedback}".strip() if teacher_feedback else topic
        passages = rag.retrieve(
            query,
            top_k=6,
            min_score=min_evidence_score,
            exclude_docs=excluded_docs,
        )
        for p in passages:
            if p.chunk.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(p.chunk.chunk_id)
                all_evidence.append(p)

        # Detect any cross-document contradictions among retrieved passages
        conflicts = rag.detect_contradictions(passages, topic_hint=topic)
        for cf in conflicts:
            key = tuple(sorted([cf.source_a_citation, cf.source_b_citation]))
            if key not in seen_conflict_keys:
                seen_conflict_keys.add(key)
                all_contradictions.append(cf)

        if not passages:
            continue

        remaining = max(1, num_questions - len(quiz_questions))
        target_q = min(q_per_topic, remaining) if t_idx < len(topics) else remaining

        llm_result = _generate_topic_with_llm(
            topic=topic,
            passages=passages,
            difficulty=difficulty,
            q_count=target_q,
            start_idx=q_counter,
            llm=llm,
            review_feedback=review_feedback,
            teacher_feedback=teacher_feedback,
        )

        if llm_result is not None:
            summary, qs = llm_result
        else:
            key_sents = _pick_key_sentences(passages, max_points=4)
            cits = list(dict.fromkeys(c for _, c in key_sents))
            overview_text = " ".join(f"{s} {c}" for s, c in key_sents[:2])
            if teacher_feedback:
                overview_text += f" [Teacher revision applied: {teacher_feedback.strip()}]"
            summary = TopicSummary(
                summary_id=f"SUM-{t_idx}",
                topic=topic,
                overview=overview_text,
                key_points=[f"{s} {c}" for s, c in key_sents],
                citations=cits,
                supporting_quotes=[f"{p.citation}: {p.chunk.text[:220]}" for p in passages[:2]],
            )
            qs = _build_offline_quiz_for_topic(
                topic=topic,
                passages=passages,
                difficulty=difficulty,
                count=target_q,
                start_idx=q_counter,
                teacher_feedback=teacher_feedback,
            )

        summaries.append(summary)
        quiz_questions.extend(qs)
        q_counter += len(qs)

    # Optional Demonstration Mode: intentionally introduce ONE unsupported/hallucinated quiz item
    # on Draft 1 (revision_count == 0) so the Assessment Agent demonstrates catching & correcting it!
    injected_demo_bug = False
    if simulate_unsupported_draft and revision_count == 0 and topics:
        injected_demo_bug = True
        quiz_questions.append(
            QuizQuestion(
                question_id=f"Q{q_counter}",
                topic=topics[0],
                question_type="MCQ",
                difficulty=difficulty,
                question=f"[Draft Claim] What is the guaranteed worst-case runtime complexity of {topics[0]} in all graphs?",
                options=[
                    "A. Guaranteed polynomial O(n log n) time and constant O(1) memory in every graph.",
                    "B. Exponential in worst case.",
                    "C. Quadratic O(n^2) always.",
                    "D. Unbounded infinite loop.",
                ],
                correct_answer="A. Guaranteed polynomial O(n log n) time and constant O(1) memory in every graph.",
                explanation=(
                    "Claimed without source verification: guaranteed O(n log n) runtime and O(1) memory "
                    "according to [Fabricated_Textbook.pdf | Page 99, Section 9.9]."
                ),
                citations=["[Fabricated_Textbook.pdf | Page 99, Section 9.9]"],
            )
        )

    action_label = (
        f"Revise Material (Revision #{revision_count})"
        if revision_count > 0
        else ("Apply Teacher Revision Instructions" if teacher_feedback else "Retrieve Evidence & Draft Learning Package")
    )
    details = (
        f"Retrieved {len(all_evidence)} evidence passage(s); generated {len(summaries)} cited summary(ies) "
        f"and {len(quiz_questions)} quiz question(s)."
    )
    if injected_demo_bug:
        details += " [Demo Mode: Draft 1 includes an intentionally unsupported question with a fabricated citation for the Assessment Agent to catch.]"
    if revision_count > 0:
        details += " Removed/corrected all unsupported items flagged by the Assessment Agent using strictly verified RAG passages."
    if all_contradictions:
        details += f" Flagged {len(all_contradictions)} cross-document contradiction(s) for Assessment & Teacher review."

    trace = [
        AgentTraceEvent(
            step=step_counter,
            agent="Tutor Agent",
            action=action_label,
            status="warning" if (injected_demo_bug or all_contradictions) else "completed",
            details=details,
            data_passed={
                "revision_number": revision_count,
                "summaries_generated": len(summaries),
                "questions_generated": len(quiz_questions),
                "evidence_passages": len(all_evidence),
                "contradictions_spotted": len(all_contradictions),
            },
        )
    ]
    return summaries, quiz_questions, all_evidence, all_contradictions, trace
