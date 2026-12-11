"""Automated 4-scenario CLI demonstration & verification suite.

Proves every Final Project rubric criterion end-to-end:
  1. Multi-agent pipeline (Planning -> Tutor -> Assessment) + Teacher Revision & Approval
  2. Assessment Reviewer catching an unsupported/hallucinated draft and forcing Tutor revision
  3. Cross-document contradiction detection + Human/Teacher escalation & conflict resolution
  4. Missing evidence handling (states limitation & escalates rather than inventing facts)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, EXPORTS_DIR, SAMPLE_DOCS_DIR
from src.graph import (
    StudyQuizOrchestrator,
    export_learning_package_markdown,
    export_learning_package_pdf,
)
from src.rag.document_loader import load_directory
from src.rag.retriever import HybridRAGIndex


def print_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def print_trace(state: dict) -> None:
    print("\n[Agent Handoff Trace]")
    for ev in state["agent_trace"]:
        print(f"  Step {ev.step} | {ev.agent:<38} | {ev.status:<18} | {ev.action}")
        print(f"           -> {ev.details}")


def main() -> None:
    chunks = load_directory(SAMPLE_DOCS_DIR)
    rag = HybridRAGIndex()
    rag.build(chunks, persist=True)

    config = AppConfig()
    orchestrator = StudyQuizOrchestrator(rag=rag, config=config)

    print(f"Engine      : {orchestrator.engine_name}")
    print(f"LLM Mode    : {orchestrator.llm.status_label()}")
    print(f"Indexed Docs: {len(rag.list_documents())} documents ({len(chunks)} cited chunks)")

    # ------------------------------------------------------------------
    # SCENARIO 1: Grounded Study Plan, Summary, Quiz + Teacher Revision & Approval
    # ------------------------------------------------------------------
    print_banner("SCENARIO 1: Grounded Package (Unit 2) + Teacher Revision & Approval")
    s1 = orchestrator.run(
        user_request="Create a study plan, summaries, and quiz for Unification, Lifting, and Forward Chaining",
        difficulty="Intermediate",
        num_questions=3,
        simulate_unsupported_draft=False,
    )
    print_trace(s1)
    assert s1["assessment_report"].status == "APPROVED_FOR_TEACHER", f"Unexpected status: {s1['assessment_report'].status}"
    assert s1["assessment_report"].grounding_score == 1.0, "Expected 100% grounding score"
    assert len(s1["summaries"]) >= 1 and len(s1["quiz_questions"]) >= 1

    # Teacher requests a revision emphasizing occurs check
    s1_rev = orchestrator.apply_teacher_decision(
        s1,
        decision="revise",
        teacher_notes="Emphasize occurs check in unification and verify citations.",
    )
    assert s1_rev["assessment_report"].status == "APPROVED_FOR_TEACHER"

    # Teacher approves final package and exports Markdown + PDF
    s1_approved = orchestrator.apply_teacher_decision(
        s1_rev,
        decision="approve",
        teacher_notes="Verified against Unit 2 notes. Approved for CS401 release.",
    )
    assert s1_approved["teacher_status"] == "APPROVED"
    md_text = export_learning_package_markdown(s1_approved)
    md_path = EXPORTS_DIR / "scenario1_approved_package.md"
    md_path.write_text(md_text, encoding="utf-8")
    pdf_path = export_learning_package_pdf(s1_approved, EXPORTS_DIR / "scenario1_approved_package.pdf")
    print(f"  [PASS] Teacher approved & exported: {md_path.name}, {pdf_path.name}")

    # ------------------------------------------------------------------
    # SCENARIO 2: Reviewer Catches Unsupported Claim & Forces Tutor Correction
    # ------------------------------------------------------------------
    print_banner("SCENARIO 2: Assessment Agent Catches Unsupported Draft & Corrects Tutor")
    s2 = orchestrator.run(
        user_request="Create a study plan and quiz on A* Search evaluation function and time complexity",
        difficulty="Intermediate",
        num_questions=3,
        simulate_unsupported_draft=True,
        excluded_docs=["Student_Handout_Errata.pdf"],
    )
    print_trace(s2)
    assert s2["revision_count"] >= 1, "Expected at least 1 reviewer-triggered revision loop!"
    assert s2["assessment_report"].status == "APPROVED_FOR_TEACHER", f"Expected clean approval after fix, got {s2['assessment_report'].status}"
    assert s2["assessment_report"].grounding_score == 1.0
    print(f"  [PASS] Reviewer caught unsupported draft, triggered {s2['revision_count']} revision(s), and verified final grounding (100%).")

    # ------------------------------------------------------------------
    # SCENARIO 3: Contradictory Evidence -> Escalate to Teacher -> Teacher Resolves
    # ------------------------------------------------------------------
    print_banner("SCENARIO 3: Contradictory Sources -> Escalation -> Teacher Resolution")
    s3 = orchestrator.run(
        user_request="Summarize Unit 3 exam weightage and minimum passing quiz score",
        difficulty="Beginner",
        num_questions=2,
        simulate_unsupported_draft=False,
    )
    print_trace(s3)
    assert s3["assessment_report"].status == "ESCALATE_HUMAN", "Expected contradiction escalation!"
    assert s3["teacher_status"] == "ESCALATED_FOR_TEACHER"
    assert len(s3["assessment_report"].contradictions) >= 1
    for cf in s3["assessment_report"].contradictions:
        print(f"  Conflict Detected: {cf.summary}")
        print(f"    Source A: {cf.source_a_citation}")
        print(f"    Source B: {cf.source_b_citation}")

    # Teacher resolves contradiction by excluding the unverified student handout errata
    s3_resolved = orchestrator.apply_teacher_decision(
        s3,
        decision="revise",
        teacher_notes="Official CS401_AI_Syllabus.pdf is authoritative; exclude unverified Student_Handout_Errata.pdf.",
        exclude_docs=["Student_Handout_Errata.pdf"],
    )
    assert s3_resolved["assessment_report"].status == "APPROVED_FOR_TEACHER", (
        f"Expected clean verification after excluding errata, got {s3_resolved['assessment_report'].status}"
    )
    print("  [PASS] Contradiction escalated cleanly, then resolved by Teacher excluding errata.")

    # ------------------------------------------------------------------
    # SCENARIO 4: Missing Evidence -> State Limitation & Escalate (No Hallucination)
    # ------------------------------------------------------------------
    print_banner("SCENARIO 4: Missing Evidence Topic -> Limitation & Human Escalation")
    s4 = orchestrator.run(
        user_request="Create a study guide and quiz on Quantum Computing and Shor's Algorithm",
        difficulty="Advanced",
        num_questions=3,
    )
    print_trace(s4)
    assert s4["assessment_report"].status == "ESCALATE_HUMAN", "Expected missing-evidence escalation!"
    assert len(s4["study_plan"].missing_topics) >= 1
    assert len(s4["summaries"]) == 0 and len(s4["quiz_questions"]) == 0
    print(f"  Escalation Reason: {s4['assessment_report'].escalation_reasons[0]}")
    print("  [PASS] Missing evidence explicitly stated; zero hallucinated facts generated.")

    print("\nALL 4 RUBRIC SCENARIOS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
