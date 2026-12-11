"""Streamlit Web App for Personalized Study & Quiz Assistant (Multi-Agent RAG + LangGraph).

Features:
  - Upload custom syllabus / lecture notes (.pdf, .md, .txt) or load built-in CS401 sample corpus
  - Switch LLM backend: Offline Grounded Engine (default, no API key), Google Gemini, OpenAI, or Local Ollama
  - One-click presets for all 4 Final Project rubric scenarios (including Reviewer Correction, Contradiction Escalation, Missing Evidence)
  - Live inter-agent handoff trace (Planning -> Tutor -> Assessment -> Revision Loop / Escalation -> Teacher Gate)
  - Interactive Quiz taker + Teacher Review Gate (Approve, Request Revision, or Exclude Conflicting Document)
  - Export approved learning package to Markdown and PDF
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import List

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, EXPORTS_DIR, SAMPLE_DOCS_DIR
from src.graph import (
    StudyQuizOrchestrator,
    export_learning_package_markdown,
    export_learning_package_pdf,
)
from src.rag.document_loader import load_directory, load_document
from src.rag.retriever import HybridRAGIndex

st.set_page_config(
    page_title="Personalized Study & Quiz Assistant | Multi-Agent RAG",
    page_icon="🎓",
    layout="wide",
)

# ---- Styling ----
st.markdown(
    """
    <style>
      .badge-ok { background:#e6f4ea; color:#137333; padding:3px 9px; border-radius:12px; font-weight:600; font-size:0.85rem; }
      .badge-warn { background:#fef7e0; color:#b06000; padding:3px 9px; border-radius:12px; font-weight:600; font-size:0.85rem; }
      .badge-err { background:#fce8e6; color:#c5221f; padding:3px 9px; border-radius:12px; font-weight:600; font-size:0.85rem; }
      .citation-pill { background:#eef3fb; color:#1b365d; padding:2px 8px; border-radius:6px; font-family:monospace; font-size:0.82rem; display:inline-block; margin:2px 4px 2px 0; }
      .trace-card { border-left:4px solid #1b365d; padding:8px 14px; margin-bottom:10px; background:#f8fafc; border-radius:0 8px 8px 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    if "rag" not in st.session_state:
        rag = HybridRAGIndex()
        chunks = load_directory(SAMPLE_DOCS_DIR)
        rag.build(chunks, persist=True)
        st.session_state["rag"] = rag
        st.session_state["loaded_mode"] = "Sample CS401 Corpus (5 PDFs)"
    if "workflow_state" not in st.session_state:
        st.session_state["workflow_state"] = None
    if "user_prompt" not in st.session_state:
        st.session_state["user_prompt"] = (
            "Create a study plan, summaries, and quiz for Unification, Lifting, and Forward Chaining"
        )
    if "sim_bug" not in st.session_state:
        st.session_state["sim_bug"] = False


init_session_state()

# ---- Sidebar: Corpus & Provider Settings ----
with st.sidebar:
    st.title("⚙️ System Controls")

    st.subheader("1. Knowledge Base (RAG)")
    uploaded_files = st.file_uploader(
        "Upload syllabus & lecture notes (.pdf, .md, .txt)",
        type=["pdf", "md", "txt"],
        accept_multiple_files=True,
    )
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        if st.button("Index Uploaded", use_container_width=True, disabled=not uploaded_files):
            new_chunks = []
            with tempfile.TemporaryDirectory() as tmpdir:
                for uf in uploaded_files:
                    tmp_path = Path(tmpdir) / uf.name
                    tmp_path.write_bytes(uf.getvalue())
                    new_chunks.extend(load_document(tmp_path))
            rag = HybridRAGIndex()
            rag.build(new_chunks, persist=True)
            st.session_state["rag"] = rag
            st.session_state["loaded_mode"] = f"Custom Upload ({len(uploaded_files)} file(s))"
            st.session_state["workflow_state"] = None
            st.success(f"Indexed {len(new_chunks)} chunks from {len(uploaded_files)} file(s).")
    with col_u2:
        if st.button("Reset Sample Docs", use_container_width=True):
            rag = HybridRAGIndex()
            chunks = load_directory(SAMPLE_DOCS_DIR)
            rag.build(chunks, persist=True)
            st.session_state["rag"] = rag
            st.session_state["loaded_mode"] = "Sample CS401 Corpus (5 PDFs)"
            st.session_state["workflow_state"] = None
            st.info("Reloaded built-in CS401 sample PDFs.")

    rag: HybridRAGIndex = st.session_state["rag"]
    st.caption(f"Active Corpus: **{st.session_state['loaded_mode']}** ({len(rag.chunks)} chunks)")
    with st.expander("View Indexed Documents", expanded=False):
        for doc_info in rag.list_documents():
            st.markdown(
                f"- **{doc_info['doc_name']}** (`{doc_info['doc_type']}`) — "
                f"{doc_info['pages']}p, {doc_info['chunks']} chunks"
            )

    st.divider()
    st.subheader("2. LLM Backend")
    provider_choice = st.selectbox(
        "Provider",
        options=["offline", "gemini", "openai", "ollama"],
        format_func=lambda x: {
            "offline": "Offline Grounded Engine (No API Key)",
            "gemini": "Google Gemini API",
            "openai": "OpenAI API",
            "ollama": "Local Ollama (Apple Silicon Metal)",
        }[x],
    )
    cfg = AppConfig(llm_provider=provider_choice)
    if provider_choice == "gemini":
        cfg.gemini_api_key = st.text_input("GOOGLE_API_KEY", value=cfg.gemini_api_key, type="password")
        cfg.gemini_model = st.text_input("Gemini Model", value=cfg.gemini_model)
    elif provider_choice == "openai":
        cfg.openai_api_key = st.text_input("OPENAI_API_KEY", value=cfg.openai_api_key, type="password")
        cfg.openai_model = st.text_input("OpenAI Model", value=cfg.openai_model)
    elif provider_choice == "ollama":
        cfg.ollama_base_url = st.text_input("Ollama URL", value=cfg.ollama_base_url)
        cfg.ollama_model = st.text_input("Ollama Model", value=cfg.ollama_model)

    st.divider()
    st.subheader("3. Quick Rubric Demo Presets")
    if st.button("1️⃣ Normal Flow (Unit 2 Logic)", use_container_width=True):
        st.session_state["user_prompt"] = (
            "Create a study plan, summaries, and quiz for Unification, Lifting, and Forward Chaining"
        )
        st.session_state["sim_bug"] = False
    if st.button("2️⃣ Reviewer Catches Unsupported Claim", use_container_width=True):
        st.session_state["user_prompt"] = (
            "Create a study plan and quiz on A* Search evaluation function and time complexity"
        )
        st.session_state["sim_bug"] = True
    if st.button("3️⃣ Contradictory Sources Escalation", use_container_width=True):
        st.session_state["user_prompt"] = (
            "Summarize Unit 3 exam weightage and minimum passing quiz score"
        )
        st.session_state["sim_bug"] = False
    if st.button("4️⃣ Missing Evidence Escalation", use_container_width=True):
        st.session_state["user_prompt"] = (
            "Create a study guide and quiz on Quantum Computing and Shor's Algorithm"
        )
        st.session_state["sim_bug"] = False

# ---- Main Header ----
orchestrator = StudyQuizOrchestrator(rag=rag, config=cfg)
st.title("🎓 Personalized Study & Quiz Assistant")
st.caption(
    f"Multi-Agent RAG Application (Planning → Tutor → Assessment → Teacher Gate) | "
    f"Engine: **{orchestrator.engine_name}** | LLM: **{orchestrator.llm.status_label()}**"
)

# ---- Request Form ----
with st.container(border=True):
    user_request = st.text_area(
        "What would you like to study or build a quiz for?",
        key="user_prompt",
        height=80,
        placeholder="e.g., Create a study plan, summaries, and quiz for A* Search and Bayes' Rule",
    )
    c1, c2, c3, c4 = st.columns([1.2, 1, 1.8, 1.2])
    with c1:
        difficulty = st.selectbox("Target Difficulty", ["Beginner", "Intermediate", "Advanced"], index=1)
    with c2:
        num_questions = st.slider("Quiz Questions", min_value=2, max_value=8, value=4)
    with c3:
        simulate_bug = st.checkbox(
            "Demo Mode: Inject unsupported claim on Draft 1 (tests Reviewer correction loop)",
            key="sim_bug",
        )
    with c4:
        all_doc_names = [str(d["doc_name"]) for d in rag.list_documents()]
        default_excluded = (
            ["Student_Handout_Errata.pdf"]
            if simulate_bug and "Student_Handout_Errata.pdf" in all_doc_names
            else []
        )
        excluded_docs = st.multiselect("Exclude Docs (Optional)", options=all_doc_names, default=default_excluded)

    run_clicked = st.button("🚀 Run Multi-Agent Pipeline", type="primary", use_container_width=True)

if run_clicked and user_request.strip():
    with st.spinner("Running Planning Agent → Tutor Agent → Assessment Agent..."):
        result_state = orchestrator.run(
            user_request=user_request.strip(),
            difficulty=difficulty,
            num_questions=num_questions,
            simulate_unsupported_draft=simulate_bug,
            excluded_docs=excluded_docs,
        )
        st.session_state["workflow_state"] = result_state

# ---- Render Results ----
state = st.session_state.get("workflow_state")
if state:
    plan = state["study_plan"]
    report = state["assessment_report"]
    t_status = state.get("teacher_status", "PENDING_APPROVAL")

    # Top KPI bar
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Assessment Verdict", report.status)
    m2.metric("Grounding Score", f"{report.grounding_score:.0%}", f"{report.verified_items}/{report.total_items_checked} verified")
    m3.metric("Reviewer Revisions", str(state.get("revision_count", 0)))
    m4.metric("Teacher Gate Status", t_status)

    # Escalation Banner if needed
    if report.status == "ESCALATE_HUMAN":
        st.error(
            "⚠️ **Escalated to Teacher / Human Review** — Missing or contradictory evidence was detected. "
            "In accordance with strict RAG grounding rules, unsupported facts were NOT invented."
        )
        for reason in report.escalation_reasons:
            st.markdown(f"- {reason}")

    tab_plan, tab_sum, tab_quiz, tab_audit, tab_teacher = st.tabs(
        [
            "📅 Study Plan",
            "📘 Cited Summaries",
            "📝 Interactive Quiz",
            "🔍 Agent Trace & Audit",
            "👩‍🏫 Teacher Review & Export",
        ]
    )

    # Tab 1: Study Plan
    with tab_plan:
        st.subheader(plan.plan_title)
        if plan.missing_topics:
            st.warning(f"Uncovered / Missing Topics Flagged by Planning Agent: {', '.join(plan.missing_topics)}")
        if plan.sessions:
            for s in plan.sessions:
                with st.container(border=True):
                    st.markdown(f"### Step {s.step}: {s.topic} ({s.duration_minutes} mins)")
                    st.markdown(f"**Prerequisites:** {', '.join(s.prerequisites)}")
                    for obj in s.objectives:
                        st.markdown(f"- {obj}")
                    cits_html = "".join(f"<span class='citation-pill'>{c}</span>" for c in s.citations)
                    st.markdown(cits_html, unsafe_allow_html=True)
        else:
            st.info("No study sessions were generated because no indexed documents matched the requested topic(s).")

    # Tab 2: Topic Summaries
    with tab_sum:
        summaries = state.get("summaries", [])
        if not summaries:
            st.info("No summaries generated due to missing evidence in indexed documents.")
        for sm in summaries:
            with st.container(border=True):
                st.markdown(f"### {sm.topic}")
                st.write(sm.overview)
                st.markdown("**Key Grounded Points:**")
                for kp in sm.key_points:
                    st.markdown(f"- {kp}")
                cits_html = "".join(f"<span class='citation-pill'>{c}</span>" for c in sm.citations)
                st.markdown(cits_html, unsafe_allow_html=True)
                with st.expander("Supporting Retrieved Excerpts"):
                    for q in sm.supporting_quotes:
                        st.caption(q)

    # Tab 3: Interactive Quiz
    with tab_quiz:
        questions = state.get("quiz_questions", [])
        if not questions:
            st.info("No quiz questions generated because evidence was missing.")
        else:
            show_answers = st.toggle("Reveal Verified Answer Key & Source Citations", value=False)
            user_answers = {}
            for q in questions:
                with st.container(border=True):
                    st.markdown(f"**{q.question_id}** `{q.question_type}` · `{q.difficulty}` · *{q.topic}*")
                    st.write(q.question)
                    if q.options:
                        user_answers[q.question_id] = st.radio(
                            f"Select answer for {q.question_id}:",
                            options=q.options,
                            index=None,
                            key=f"ans_{q.question_id}_{state.get('step_counter', 0)}",
                        )
                    else:
                        user_answers[q.question_id] = st.text_input(
                            f"Your answer for {q.question_id}:",
                            key=f"ans_{q.question_id}_{state.get('step_counter', 0)}",
                        )

                    if show_answers:
                        st.success(f"**Verified Answer:** {q.correct_answer}")
                        st.markdown(f"**Explanation:** {q.explanation}")
                        cits_html = "".join(f"<span class='citation-pill'>{c}</span>" for c in q.citations)
                        st.markdown(cits_html, unsafe_allow_html=True)

            if st.button("Grade My MCQ Answers"):
                mcq_qs = [q for q in questions if q.options]
                if mcq_qs:
                    correct = sum(1 for q in mcq_qs if user_answers.get(q.question_id) == q.correct_answer)
                    pct = round(100 * correct / len(mcq_qs))
                    st.info(f"MCQ Score: **{correct}/{len(mcq_qs)} ({pct}%)** — Toggle 'Reveal Verified Answer Key' above to inspect source-cited explanations.")

    # Tab 4: Agent Handoff Trace & Evidence Audit
    with tab_audit:
        st.subheader("Inter-Agent Execution Trace")
        for ev in state.get("agent_trace", []):
            st.markdown(
                f"<div class='trace-card'><strong>Step {ev.step} — {ev.agent}</strong> "
                f"(<code>{ev.status}</code>): <em>{ev.action}</em><br/>{ev.details}</div>",
                unsafe_allow_html=True,
            )
            with st.expander(f"Payload passed at Step {ev.step}", expanded=False):
                st.json(ev.data_passed)

        if report.contradictions:
            st.subheader("⚠️ Detected Cross-Document Contradictions")
            for cf in report.contradictions:
                with st.container(border=True):
                    st.error(f"**{cf.topic}** ({cf.conflict_type}): {cf.summary}")
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown(f"**Source A:** `{cf.source_a_citation}`")
                        st.caption(cf.source_a_excerpt)
                    with col_b:
                        st.markdown(f"**Source B:** `{cf.source_b_citation}`")
                        st.caption(cf.source_b_excerpt)

        if report.flagged_issues:
            st.subheader("Assessment Agent Audit Findings")
            for iss in report.flagged_issues:
                st.warning(f"**[{iss.item_id}] {iss.issue_type}:** {iss.description} — *Fix:* {iss.suggested_fix}")

        with st.expander("Inspect Raw Retrieved RAG Passages", expanded=False):
            for idx, p in enumerate(state.get("retrieved_evidence", []), start=1):
                st.markdown(f"**#{idx}** (score `{p.score:.3f}`) `{p.citation}`")
                st.caption(p.chunk.text)

    # Tab 5: Teacher Review & Export Gate
    with tab_teacher:
        st.subheader("👩‍🏫 Teacher Approval & Revision Gate")
        if t_status == "APPROVED":
            st.success("✅ This learning package has been **APPROVED** by the Teacher for student release.")
        elif t_status == "ESCALATED_FOR_TEACHER":
            st.error("🚨 **Escalated Package:** Resolve source conflicts or upload missing materials before approving.")
        else:
            st.info("⏳ Package verified by Assessment Agent. Review below to **Approve** or **Request Revision**.")

        teacher_notes = st.text_area(
            "Teacher Notes / Revision Instructions",
            placeholder="e.g., Emphasize occurs check in Unification, or exclude unverified Student_Handout_Errata.pdf",
        )

        # Quick conflict-resolution selector if contradictions exist
        conflict_docs: List[str] = []
        if report.contradictions:
            candidate_docs = sorted(
                {
                    d["doc_name"]
                    for d in rag.list_documents()
                    if d["doc_name"] not in state.get("excluded_docs", [])
                }
            )
            conflict_docs = st.multiselect(
                "Exclude Unverified / Conflicting Source(s) on Re-run",
                options=candidate_docs,
                default=[d for d in candidate_docs if "errata" in d.lower()],
            )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("✅ Approve Final Package", type="primary", use_container_width=True):
                st.session_state["workflow_state"] = orchestrator.apply_teacher_decision(
                    state,
                    decision="approve",
                    teacher_notes=teacher_notes,
                )
                st.rerun()
        with b2:
            if st.button("🔁 Request Revision / Resolve Conflict", use_container_width=True):
                with st.spinner("Re-running Tutor Agent → Assessment Agent with Teacher instructions..."):
                    st.session_state["workflow_state"] = orchestrator.apply_teacher_decision(
                        state,
                        decision="revise",
                        teacher_notes=teacher_notes,
                        exclude_docs=conflict_docs,
                    )
                st.rerun()

        st.divider()
        st.subheader("📦 Export Learning Package")
        md_content = export_learning_package_markdown(state)
        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            st.download_button(
                "⬇️ Download Markdown (.md)",
                data=md_content.encode("utf-8"),
                file_name="approved_learning_package.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with exp_c2:
            pdf_out = EXPORTS_DIR / "approved_learning_package.pdf"
            export_learning_package_pdf(state, pdf_out)
            st.download_button(
                "⬇️ Download PDF (.pdf)",
                data=pdf_out.read_bytes(),
                file_name="approved_learning_package.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
