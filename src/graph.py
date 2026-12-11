"""LangGraph multi-agent workflow orchestrating Planning, Tutor, Assessment, and Teacher Review.

Graph topology:
  START -> planning_agent -> tutor_agent -> assessment_agent
    |-- (if NEEDS_REVISION & revision_count < max_revisions) --> tutor_agent  [correction loop]
    |-- (if ESCALATE_HUMAN)                                  --> teacher_review_gate -> END
    |-- (if APPROVED_FOR_TEACHER)                            --> teacher_review_gate -> END

Supports Teacher Revision re-entry (teacher feeds instructions or resolves conflicts by
excluding unverified sources -> re-runs tutor_agent -> assessment_agent -> teacher_review_gate).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, TypedDict

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from src.agents.assessment_agent import run_assessment_agent
from src.agents.planning_agent import run_planning_agent
from src.agents.tutor_agent import run_tutor_agent
from src.config import AppConfig
from src.llm_provider import LLMProvider
from src.models import (
    AgentTraceEvent,
    AssessmentReport,
    ContradictionFinding,
    QuizQuestion,
    RetrievedPassage,
    StudyPlan,
    TopicSummary,
)
from src.rag.retriever import HybridRAGIndex

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    StateGraph = None
    START = "__start__"
    END = "__end__"


class StudyAssistantState(TypedDict, total=False):
    user_request: str
    difficulty: str
    num_questions: int
    simulate_unsupported_draft: bool
    excluded_docs: List[str]
    max_revisions: int
    revision_count: int
    step_counter: int
    review_feedback: str
    teacher_feedback: str

    # Inter-agent structured artifacts
    study_plan: Optional[StudyPlan]
    summaries: List[TopicSummary]
    quiz_questions: List[QuizQuestion]
    retrieved_evidence: List[RetrievedPassage]
    detected_contradictions: List[ContradictionFinding]
    assessment_report: Optional[AssessmentReport]
    agent_trace: List[AgentTraceEvent]

    # Human-in-the-loop Teacher Review Gate state
    human_review_required: bool
    teacher_status: str  # "PENDING_APPROVAL" | "ESCALATED_FOR_TEACHER" | "APPROVED" | "REVISION_REQUESTED"
    teacher_notes: str
    engine: str


class StudyQuizOrchestrator:
    """Multi-agent RAG orchestrator backed by LangGraph StateGraph."""

    def __init__(
        self,
        rag: HybridRAGIndex,
        config: Optional[AppConfig] = None,
    ):
        self.rag = rag
        self.config = config or AppConfig()
        self.llm = LLMProvider(self.config)
        self._graph = self._build_graph() if LANGGRAPH_AVAILABLE else None
        self._revision_graph = self._build_revision_graph() if LANGGRAPH_AVAILABLE else None

    @property
    def engine_name(self) -> str:
        return "LangGraph StateGraph" if LANGGRAPH_AVAILABLE else "LangGraph-Compatible Runner (Install langgraph via setup_mac.sh)"

    # ---- Graph Nodes ----
    def _planning_node(self, state: StudyAssistantState) -> StudyAssistantState:
        step = state.get("step_counter", 0) + 1
        excluded = set(state.get("excluded_docs", []))
        plan, trace = run_planning_agent(
            user_request=state["user_request"],
            rag=self.rag,
            llm=self.llm,
            difficulty=state.get("difficulty", "Intermediate"),
            min_evidence_score=self.config.min_evidence_score,
            excluded_docs=excluded,
            step_counter=step,
        )
        return {
            **state,
            "step_counter": step,
            "study_plan": plan,
            "agent_trace": list(state.get("agent_trace", [])) + trace,
        }

    def _tutor_node(self, state: StudyAssistantState) -> StudyAssistantState:
        step = state.get("step_counter", 0) + 1
        excluded = set(state.get("excluded_docs", []))
        summaries, questions, evidence, contradictions, trace = run_tutor_agent(
            study_plan=state["study_plan"],
            rag=self.rag,
            llm=self.llm,
            num_questions=state.get("num_questions", 4),
            difficulty=state.get("difficulty", "Intermediate"),
            min_evidence_score=self.config.min_evidence_score,
            revision_count=state.get("revision_count", 0),
            review_feedback=state.get("review_feedback", ""),
            teacher_feedback=state.get("teacher_feedback", ""),
            simulate_unsupported_draft=state.get("simulate_unsupported_draft", False),
            excluded_docs=excluded,
            step_counter=step,
        )
        return {
            **state,
            "step_counter": step,
            "summaries": summaries,
            "quiz_questions": questions,
            "retrieved_evidence": evidence,
            "detected_contradictions": contradictions,
            "agent_trace": list(state.get("agent_trace", [])) + trace,
        }

    def _assessment_node(self, state: StudyAssistantState) -> StudyAssistantState:
        step = state.get("step_counter", 0) + 1
        rev_count = state.get("revision_count", 0)
        max_rev = state.get("max_revisions", self.config.max_revisions)
        report, trace = run_assessment_agent(
            study_plan=state["study_plan"],
            summaries=state.get("summaries", []),
            quiz_questions=state.get("quiz_questions", []),
            retrieved_evidence=state.get("retrieved_evidence", []),
            detected_contradictions=state.get("detected_contradictions", []),
            rag=self.rag,
            llm=self.llm,
            revision_count=rev_count,
            max_revisions=max_rev,
            min_grounding_overlap=self.config.min_grounding_overlap,
            step_counter=step,
        )
        next_rev = rev_count + 1 if report.status == "NEEDS_REVISION" else rev_count
        return {
            **state,
            "step_counter": step,
            "revision_count": next_rev,
            "review_feedback": report.feedback_for_tutor if report.status == "NEEDS_REVISION" else "",
            "assessment_report": report,
            "agent_trace": list(state.get("agent_trace", [])) + trace,
        }

    def _teacher_gate_node(self, state: StudyAssistantState) -> StudyAssistantState:
        step = state.get("step_counter", 0) + 1
        report: AssessmentReport = state["assessment_report"]
        escalated = report.status == "ESCALATE_HUMAN"
        teacher_status = "ESCALATED_FOR_TEACHER" if escalated else "PENDING_APPROVAL"
        trace_event = AgentTraceEvent(
            step=step,
            agent="Teacher Review Gate (Human-in-the-Loop)",
            action="Await Teacher Approval or Resolution",
            status="escalated" if escalated else "pending_human",
            details=(
                "Escalated package requires teacher decision (resolve conflict or upload missing notes) before approval."
                if escalated
                else "Verified learning package is ready for Teacher approval or revision request."
            ),
            data_passed={
                "teacher_status": teacher_status,
                "grounding_score": report.grounding_score,
                "escalation_count": len(report.escalation_reasons),
            },
        )
        return {
            **state,
            "step_counter": step,
            "human_review_required": True,
            "teacher_status": teacher_status,
            "agent_trace": list(state.get("agent_trace", [])) + [trace_event],
        }

    @staticmethod
    def _route_after_assessment(state: StudyAssistantState) -> str:
        report: AssessmentReport = state["assessment_report"]
        if report.status == "NEEDS_REVISION":
            return "revise"
        if report.status == "ESCALATE_HUMAN":
            return "escalate"
        return "ready_for_teacher"

    def _build_graph(self):
        builder = StateGraph(StudyAssistantState)
        builder.add_node("planning_agent", self._planning_node)
        builder.add_node("tutor_agent", self._tutor_node)
        builder.add_node("assessment_agent", self._assessment_node)
        builder.add_node("teacher_review_gate", self._teacher_gate_node)

        builder.add_edge(START, "planning_agent")
        builder.add_edge("planning_agent", "tutor_agent")
        builder.add_edge("tutor_agent", "assessment_agent")
        builder.add_conditional_edges(
            "assessment_agent",
            self._route_after_assessment,
            {
                "revise": "tutor_agent",
                "escalate": "teacher_review_gate",
                "ready_for_teacher": "teacher_review_gate",
            },
        )
        builder.add_edge("teacher_review_gate", END)
        return builder.compile()

    def _build_revision_graph(self):
        """Sub-graph re-entering at Tutor Agent when a Teacher requests revisions."""
        builder = StateGraph(StudyAssistantState)
        builder.add_node("tutor_agent", self._tutor_node)
        builder.add_node("assessment_agent", self._assessment_node)
        builder.add_node("teacher_review_gate", self._teacher_gate_node)

        builder.add_edge(START, "tutor_agent")
        builder.add_edge("tutor_agent", "assessment_agent")
        builder.add_conditional_edges(
            "assessment_agent",
            self._route_after_assessment,
            {
                "revise": "tutor_agent",
                "escalate": "teacher_review_gate",
                "ready_for_teacher": "teacher_review_gate",
            },
        )
        builder.add_edge("teacher_review_gate", END)
        return builder.compile()

    def _run_fallback(self, state: StudyAssistantState, start_at_tutor: bool = False) -> StudyAssistantState:
        if not start_at_tutor:
            state = self._planning_node(state)
        while True:
            state = self._tutor_node(state)
            state = self._assessment_node(state)
            route = self._route_after_assessment(state)
            if route != "revise":
                break
        state = self._teacher_gate_node(state)
        return state

    # ---- Public API ----
    def run(
        self,
        user_request: str,
        difficulty: str = "Intermediate",
        num_questions: int = 4,
        simulate_unsupported_draft: bool = False,
        excluded_docs: Optional[List[str]] = None,
    ) -> StudyAssistantState:
        initial_state: StudyAssistantState = {
            "user_request": user_request.strip(),
            "difficulty": difficulty,
            "num_questions": num_questions,
            "simulate_unsupported_draft": simulate_unsupported_draft,
            "excluded_docs": list(excluded_docs or []),
            "max_revisions": self.config.max_revisions,
            "revision_count": 0,
            "step_counter": 0,
            "review_feedback": "",
            "teacher_feedback": "",
            "agent_trace": [],
            "human_review_required": True,
            "teacher_status": "PENDING_APPROVAL",
            "teacher_notes": "",
            "engine": self.engine_name,
        }
        if self._graph is not None:
            return self._graph.invoke(initial_state)
        return self._run_fallback(initial_state, start_at_tutor=False)

    def apply_teacher_decision(
        self,
        state: StudyAssistantState,
        decision: str,
        teacher_notes: str = "",
        exclude_docs: Optional[List[str]] = None,
    ) -> StudyAssistantState:
        """Process Teacher approval, revision request, or conflict-resolution re-run."""
        step = state.get("step_counter", 0) + 1
        trace = list(state.get("agent_trace", []))

        if decision == "approve":
            trace.append(
                AgentTraceEvent(
                    step=step,
                    agent="Teacher (Human Reviewer)",
                    action="Approve Final Learning Package",
                    status="approved",
                    details=teacher_notes.strip() or "Teacher verified citations and approved package for student release.",
                    data_passed={"decision": "APPROVED"},
                )
            )
            return {
                **state,
                "step_counter": step,
                "teacher_status": "APPROVED",
                "teacher_notes": teacher_notes.strip(),
                "human_review_required": False,
                "agent_trace": trace,
            }

        # Teacher requested revision or excluded conflicting unverified document(s)
        updated_excluded = list(dict.fromkeys(list(state.get("excluded_docs", [])) + list(exclude_docs or [])))
        action_desc = "Resolve Conflict & Re-verify" if exclude_docs else "Request Tutor Revision"
        trace.append(
            AgentTraceEvent(
                step=step,
                agent="Teacher (Human Reviewer)",
                action=action_desc,
                status="revision_requested",
                details=(
                    f"Teacher instructions: {teacher_notes.strip() or 'Re-generate using authoritative sources only.'}"
                    + (f" Excluded documents: {updated_excluded}" if updated_excluded else "")
                ),
                data_passed={"decision": "REVISE", "excluded_docs": updated_excluded},
            )
        )
        revised_state: StudyAssistantState = {
            **state,
            "step_counter": step,
            "excluded_docs": updated_excluded,
            "teacher_feedback": teacher_notes.strip(),
            "simulate_unsupported_draft": False,
            "revision_count": 0,
            "review_feedback": "",
            "agent_trace": trace,
        }
        if self._revision_graph is not None:
            return self._revision_graph.invoke(revised_state)
        return self._run_fallback(revised_state, start_at_tutor=True)


def export_learning_package_markdown(state: StudyAssistantState) -> str:
    """Format the verified learning package as clean Markdown with citations & audit trail."""
    plan: StudyPlan = state["study_plan"]
    report: AssessmentReport = state["assessment_report"]
    lines: List[str] = [
        f"# {plan.plan_title}",
        "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Orchestration Engine:** {state.get('engine', 'LangGraph StateGraph')}",
        f"- **Difficulty:** {plan.target_difficulty}",
        f"- **Assessment Grounding Score:** {report.grounding_score:.0%} ({report.verified_items}/{report.total_items_checked} verified)",
        f"- **Teacher Review Status:** {state.get('teacher_status', 'PENDING_APPROVAL')}",
    ]
    if state.get("teacher_notes"):
        lines.append(f"- **Teacher Notes:** {state['teacher_notes']}")
    lines.append("")

    if report.escalation_reasons:
        lines.append("## Escalations & Evidence Limitations")
        for r in report.escalation_reasons:
            lines.append(f"- {r}")
        lines.append("")

    lines.append("## 1. Personalized Study Plan")
    if plan.sessions:
        for s in plan.sessions:
            lines.append(f"### Step {s.step}: {s.topic} ({s.duration_minutes} min)")
            lines.append(f"- **Prerequisites:** {', '.join(s.prerequisites)}")
            for obj in s.objectives:
                lines.append(f"- {obj}")
            lines.append(f"- **Citations:** {', '.join(s.citations)}")
            lines.append("")
    else:
        lines.append("_No study sessions generated because requested topic(s) lack evidence in indexed documents._")
        lines.append("")

    lines.append("## 2. Cited Topic Summaries")
    for sm in state.get("summaries", []):
        lines.append(f"### {sm.topic}")
        lines.append(sm.overview)
        lines.append("")
        for kp in sm.key_points:
            lines.append(f"- {kp}")
        lines.append(f"**Citations:** {', '.join(sm.citations)}")
        lines.append("")

    lines.append("## 3. Verified Quiz & Answer Key")
    for q in state.get("quiz_questions", []):
        lines.append(f"### {q.question_id} ({q.question_type} | {q.difficulty}) — {q.topic}")
        lines.append(q.question)
        for opt in q.options:
            lines.append(f"- {opt}")
        lines.append(f"- **Answer:** {q.correct_answer}")
        lines.append(f"- **Explanation:** {q.explanation}")
        lines.append(f"- **Citations:** {', '.join(q.citations)}")
        lines.append("")

    return "\n".join(lines)


def export_learning_package_pdf(state: StudyAssistantState, output_path: Path) -> Path:
    """Export the approved learning package to a formatted PDF file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("PkgTitle", parent=styles["Title"], fontSize=17, textColor=colors.HexColor("#1B365D"))
    h2 = ParagraphStyle("PkgH2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1B365D"), spaceBefore=10)
    body = ParagraphStyle("PkgBody", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=6)

    def esc(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    plan: StudyPlan = state["study_plan"]
    report: AssessmentReport = state["assessment_report"]
    story = [
        Paragraph(esc(plan.plan_title), title_style),
        Paragraph(
            esc(
                f"Teacher Status: {state.get('teacher_status')} | Grounding Score: {report.grounding_score:.0%} "
                f"| Difficulty: {plan.target_difficulty}"
            ),
            body,
        ),
        Spacer(1, 8),
        Paragraph("1. Study Plan", h2),
    ]
    for s in plan.sessions:
        story.append(Paragraph(esc(f"Step {s.step}: {s.topic} ({s.duration_minutes} min)"), body))
        for obj in s.objectives:
            story.append(Paragraph(esc(f"• {obj}"), body))
        story.append(Paragraph(esc(f"Citations: {', '.join(s.citations)}"), body))

    story.append(Paragraph("2. Topic Summaries", h2))
    for sm in state.get("summaries", []):
        story.append(Paragraph(esc(sm.topic), h2))
        story.append(Paragraph(esc(sm.overview), body))
        for kp in sm.key_points:
            story.append(Paragraph(esc(f"• {kp}"), body))

    story.append(Paragraph("3. Quiz & Verified Answer Key", h2))
    for q in state.get("quiz_questions", []):
        story.append(Paragraph(esc(f"{q.question_id} [{q.question_type}]: {q.question}"), body))
        for opt in q.options:
            story.append(Paragraph(esc(f"   {opt}"), body))
        story.append(Paragraph(esc(f"Answer: {q.correct_answer}"), body))
        story.append(Paragraph(esc(f"Explanation: {q.explanation}"), body))
        story.append(Paragraph(esc(f"Citations: {', '.join(q.citations)}"), body))
        story.append(Spacer(1, 4))

    doc.build(story)
    return output_path
