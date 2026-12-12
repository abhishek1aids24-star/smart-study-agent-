# Personalized Study and Quiz Assistant (Multi-Agent RAG + LangGraph)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://finalprojecta1.streamlit.app/)

A working **multi-agent RAG application** built with **LangGraph** and **Streamlit**, deployed live on **Streamlit Community Cloud** and engineered to run cleanly out-of-the-box on **Apple Silicon (Mac M2 Air, `arm64`)** without native C++ build failures.

* **Live Deployed App (Streamlit Community Cloud):** [https://finalprojecta1.streamlit.app/](https://finalprojecta1.streamlit.app/)
* **GitHub Repository:** [https://github.com/abhishek1aids24-star/smart-study-agent-](https://github.com/abhishek1aids24-star/smart-study-agent-)

---

## Project Criteria & Rubric Coverage

| Requirement | Implementation in This Project |
| :--- | :--- |
| **At least 3 agents with distinct responsibilities** | 1. **Planning Agent** (`src/agents/planning_agent.py`): Reads syllabus & notes, identifies covered/missing topics, builds sequenced study plan.<br>2. **Tutor Agent** (`src/agents/tutor_agent.py`): Retrieves RAG evidence passages, writes cited topic summaries & quizzes, applies reviewer/teacher revisions.<br>3. **Assessment Agent** (`src/agents/assessment_agent.py`): Audits every summary & quiz answer against cited chunks, checks numeric/complexity grounding, flags contradictions & missing evidence. |
| **Pass structured results between agents** | Typed Pydantic models (`StudyPlan`, `TopicSummary`, `QuizQuestion`, `RetrievedPassage`, `AssessmentReport`, `AgentTraceEvent`) flow through LangGraph `StateGraph` (`src/graph.py`). |
| **Reviewer corrects or escalates unsupported responses** | • **Auto-Correction Loop (`NEEDS_REVISION`):** Assessment Agent catches missing/fabricated citations or ungrounded claims and routes back to Tutor Agent with itemized fixes.<br>• **Human Escalation (`ESCALATE_HUMAN`):** Missing topics or cross-document contradictions halt auto-publication and escalate to Teacher Review. |
| **RAG indexing, retrieval & page/section citations** | `HybridRAGIndex` (`src/rag/retriever.py`) indexes uploaded `.pdf`, `.md`, and `.txt` files with TF-IDF cosine + BM25 hybrid retrieval and exact `[Document | Page X, Section Y]` citations. |
| **Teacher approval or revision gate** | Mandatory **Teacher Review Gate** lets an instructor approve final packages, request targeted Tutor revisions, or resolve contradictions by excluding unverified sources, then export to `.md` or `.pdf`. |
| **Deployment & Submission** | Deployed live on **Streamlit Community Cloud** directly from GitHub (`app.py`), with credentials kept strictly out of the repository (configured via Streamlit Secrets / local `.env`). |

---

## Live Deployment (Streamlit Community Cloud)

This application is deployed as a hosted web app on **Streamlit Community Cloud**:

* **Live URL:** [https://finalprojecta1.streamlit.app/](https://finalprojecta1.streamlit.app/)
* **Deployment Source:** Connected to branch `main` with entry point `app.py` and dependencies from `requirements.txt`.
* **Runtime Mode:** Runs out-of-the-box in **Offline Grounded Engine** mode with zero API keys required. Optional live LLM backends (**Google Gemini** / **OpenAI**) are configured securely through **Streamlit Cloud → App Settings → Secrets** (never committed to Git).

### Reproducing the Streamlit Cloud Deployment
1. Fork or push this repository to GitHub (ensure `.env` and `.streamlit/secrets.toml` are not committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select repository `abhishek1aids24-star/smart-study-agent-`, branch `main`, and main file path `app.py`.
4. *(Optional)* Add `LLM_PROVIDER` and API keys under **Advanced settings → Secrets**.
5. Click **Deploy**.

---

## Quick Start on Mac M2 Air (Apple Silicon)

```bash
# 1. Clone and enter the project folder
git clone [https://github.com/abhishek1aids24-star/smart-study-agent-.git](https://github.com/abhishek1aids24-star/smart-study-agent-.git)
cd smart-study-agent-

# 2. One-command setup (creates .venv and installs arm64-safe packages)
bash setup_mac.sh

# 3. Run the automated 4-scenario rubric verification suite
bash run_demo.sh

# 4. Launch the interactive Streamlit web app locally (http://localhost:8501)
bash run_app.sh
```

> **Zero-API-Key Guarantee:** By default, `.env` sets `LLM_PROVIDER=offline`, which runs the full LangGraph multi-agent RAG workflow using deterministic grounded synthesis. You can optionally switch to **Google Gemini**, **OpenAI**, or **Local Ollama** (Apple Silicon Metal) in `.env` or directly in the Streamlit sidebar.

---

## Built-In 4 Rubric Demo Scenarios

Run `bash run_demo.sh` or click the **Quick Rubric Demo Presets** in the Streamlit sidebar (works both locally and on the [live Streamlit app](https://finalprojecta1.streamlit.app/)):

1. **Grounded Study Plan, Summaries & Quiz + Teacher Revision & Approval** — Runs Planning → Tutor → Assessment on Unit 2 (Unification, Lifting, Forward Chaining), applies Teacher revision feedback, and approves/exports Markdown + PDF.
2. **Assessment Reviewer Catches Unsupported Claim & Forces Tutor Correction** — Draft 1 injects an unsupported complexity claim (`O(n log n)` / `O(1)`) with a fabricated citation (`[Fabricated_Textbook.pdf | Page 99, Section 9.9]`). Assessment Agent rejects Draft 1 (`NEEDS_REVISION`), routes back to Tutor Agent, and verifies Draft 2 at 100% grounding.
3. **Cross-Document Contradiction Detection & Teacher Resolution** — Detects conflicting Unit 3 exam weightage & passing score rules between `CS401_AI_Syllabus.pdf` (30% / 60%) and `Student_Handout_Errata.pdf` (45% / 75%), escalates (`ESCALATE_HUMAN`), and re-verifies once the Teacher excludes the unverified errata.
4. **Missing Evidence Handling (No Hallucination)** — Asking about *"Quantum Computing and Shor's Algorithm"* triggers `ESCALATE_HUMAN` with 0 fabricated notes/questions and an explicit limitation message.

---

## Architecture Diagram

```text
User Request + Uploaded Syllabus & Notes (.pdf / .md / .txt)
                        │
                        ▼
         [ Hybrid TF-IDF + BM25 RAG Index ]
                        │
                        ▼
        ┌───────────────────────────────┐
        │   1. Planning Agent           │  -> StudyPlan (topics, sessions, missing_topics)
        └───────────────┬───────────────┘
                        ▼
        ┌───────────────────────────────┐
        │   2. Tutor Agent              │◄───────────────────────┐
        └───────────────┬───────────────┘                        │
                        │ Summaries, Quiz, Evidence, Conflicts   │ NEEDS_REVISION
                        ▼                                        │ (Feedback Loop)
        ┌───────────────────────────────┐                        │
        │   3. Assessment Agent         │────────────────────────┘
        └───────────────┬───────────────┘
                        │ APPROVED_FOR_TEACHER or ESCALATE_HUMAN
                        ▼
        ┌───────────────────────────────┐
        │   4. Teacher Review Gate      │  -> Approve (MD/PDF Export)
        │      (Human-in-the-Loop)      │  -> Request Revision / Exclude Conflicting Source
        └───────────────────────────────┘
```
