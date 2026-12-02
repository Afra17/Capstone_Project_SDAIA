# فَــزْعَــة | Fazaa

### AI-Powered RFP Analysis & Vendor Proposal Evaluation

Fazaa is a multi-agent AI assistant built as a SDAIA capstone project to support government procurement teams in reviewing Requests for Proposals (RFPs) and comparing vendor submissions. It transforms lengthy documents into structured evaluation criteria, retrieves supporting evidence from each proposal, calculates weighted scores, and generates reviewable vendor reports.

The system combines LLM-based document understanding with retrieval-augmented generation (RAG), deterministic scoring, and a separate AI moderation stage. It is designed to support procurement reviewers, not replace their final judgment.

## System architecture

![Fazaa system architecture](docs/architecture.svg)

The pipeline has two phases: an RFP is processed once to produce a shared set of weighted technical criteria; each vendor proposal then follows its own evidence extraction, scoring, and verification workflow.

## Key capabilities

- **RFP analysis:** Parse documents into Markdown, identify relevant sections, extract requirements, and filter for meaningful technical and operational criteria.
- **Evidence-based evaluation:** Search vendor proposals for relevant evidence using multilingual embeddings, FAISS vector indexes, and Maximum Marginal Relevance (MMR).
- **Structured outputs:** Use Pydantic schemas and JSON artifacts to pass data between stages.
- **Hybrid scoring:** Combine LLM-generated evidence classifications with deterministic Python scoring rules, including zero scores for missing evidence.
- **Moderation:** Audit the consistency of evidence and scores, apply supported adjustments, and recompute weighted totals.
- **Interactive dashboard:** Upload documents, track processing jobs, compare vendors, and inspect executive summaries, strengths, gaps, audit notes, and requirement-level scores.

## How it works

| Stage | Component | Responsibility |
| --- | --- | --- |
| Preprocessing | Document and proposal processors | Convert source documents to Markdown and clean extracted content. |
| A1 | RFP Strategic Scout | Select and prioritize relevant RFP sections. |
| A2 | Contextual Analyst | Extract mandatory requirements, obligations, values, and deadlines. |
| A3 | Strategic Requirement Auditor (LLM-as-a-Judge) | Filter non-evaluative administrative items and assign impact weights from 1 to 5. |
| A4 | Response Analyst | Index each proposal independently and retrieve evidence for the refined requirements. |
| A5 | Vendor Scoring | Classify compliance and evidence quality; calculate weighted scores programmatically. |
| A6 | Moderator | Review evidence and scores, enforce missing-evidence rules, and generate a verified report. |

A1–A3 run as a sequential CrewAI workflow. The vendor pipeline runs A4, A5, and A6 per proposal through the Python orchestration layer. The frontend then collects verified reports and builds the vendor leaderboard.

### Retrieval and scoring

The Response Analyst uses the Hugging Face `intfloat/multilingual-e5-base` embedding model with FAISS. Proposal text is split into chunks of 1,000 characters with 180 characters of overlap. MMR retrieval helps select relevant, diverse supporting passages.

The scoring stage maps compliance to a base score (1.0 for compliant, 0.6 for partial compliance, and 0 for non-compliant or unclear). Evidence strength and relevance determine a quality multiplier.

```text
Normalized score = Compliance score × Evidence quality multiplier
Weighted points  = Normalized score × Requirement impact weight
Vendor score (%) = Sum of weighted points / Sum of impact weights × 100
```

Missing evidence is forced to zero. The moderator reviews the initial scorecard, suggests adjustments, and recomputes totals in code. Numerical calculations are deterministic for given input classifications; LLM-generated classifications themselves can vary between runs.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Agent orchestration | CrewAI, Python |
| LLM | OpenAI GPT-4o-mini |
| Document processing | agentic-doc, Unstructured, Markdown |
| Retrieval | LangChain, Hugging Face embeddings, FAISS, MMR |
| Structured data | Pydantic, JSON |
| Backend | FastAPI, Uvicorn |
| User interface | Streamlit, Pandas |

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── uv.lock
├── docs/
│   └── architecture.svg
└── src/
    ├── BackEnd.py                  # Upload, job status, and result APIs
    ├── app-1.py                    # Streamlit evaluation dashboard
    ├── supabase_config.py          # Supabase helper
    ├── Agents/
    │   ├── RFP_Strategic_Scout_A1.py
    │   ├── Contextual_Analyst_A2.py
    │   ├── llm_as_judge_A3.py
    │   ├── Response_analyst_A4.py
    │   ├── Scoring_A5.py
    │   ├── Moderator_A6.py
    │   ├── crew_manager.py
    │   └── utils/
    │       ├── document_processor.py
    │       └── proposal_processor.py
    ├── data/
    │   ├── raw/                    # Example source documents
    │   └── processed/              # Cleaned proposal Markdown
    └── outputs/                    # Requirements, evidence, scorecards, reports
```

## Local setup

Run these commands from the repository root in an isolated Python environment. This is a development prototype; dependency versions and the full setup have not been independently reproduced for this documentation update.

```bash
git clone https://github.com/Afra17/Capstone_Project_SDAIA.git
cd Capstone_Project_SDAIA
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the listed dependencies plus packages imported by the application but missing from the current requirements file:

```bash
python -m pip install -r requirements.txt
python -m pip install agentic-doc streamlit reportlab pillow requests python-multipart
```

Create a local `.env` file and configure your own credentials:

```dotenv
OPENAI_API_KEY=your_openai_api_key
VISION_AGENT_API_KEY=your_document_parsing_api_key
BACKEND_BASE_URL=http://localhost:8000
```

The document parser requires its own service configuration. Check the installed parser version for its credential requirements. Do not commit API keys or confidential RFPs/proposals.

Start the API:

```bash
python -m uvicorn src.BackEnd:app --host 127.0.0.1 --port 8000
```

In a second terminal with the same environment activated, start the dashboard:

```bash
python -m streamlit run src/app-1.py
```

Open the Streamlit URL printed in the terminal. Upload an RFP and at least one vendor proposal, then select **Run Evaluation**. The API accepts PDF and DOCX extensions; end-to-end DOCX compatibility with the configured parser has not been verified here. Use PDF for the supplied example workflow.

### API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/upload-rfp` | Upload and process the RFP; returns a job ID. |
| POST | `/upload-vendors` | Upload one or more vendor proposals; returns job IDs. |
| GET | `/status/{job_id}` | Poll job state. |
| GET | `/result/{job_id}` | Retrieve vendor evaluation results. |

FastAPI's interactive API documentation is available at `http://127.0.0.1:8000/docs` while the backend is running.

## Example outputs

The repository contains example artifacts for one RFP and three vendor proposals, including:

- [Refined evaluation criteria](src/outputs/strategic_refined_requirements.json)
- [Example evidence report](src/outputs/evidence_vendor_a_cleaned.md.json)
- [Example scorecard](src/outputs/scorecard_evidence_vendor_a_cleaned.md.json)
- [Verified vendor report](src/outputs/verified_report_vendor_a_cleaned.json)
- [Example leaderboard](src/outputs/agent6_moderator/verified_leaderboard.json)

These saved artifacts demonstrate the evaluation workflow; they are not an independently validated accuracy benchmark. The sample leaderboard also contains unresolved vendor names and machine-specific report paths.

## Current scope and limitations

- This capstone is a decision-support prototype, not a production-ready procurement platform or a certification of vendor compliance.
- The RFP auditor focuses on competitive evaluation criteria; legal and administrative requirements still require a separate human compliance review.
- LLM and retrieval outputs may be incomplete or incorrect. Review quoted evidence and scoring decisions before using results.
- Job state is stored in memory and output files are shared locally; concurrent multi-user operation and durable job storage need further engineering.
- Use only trusted FAISS index files, since the current implementation enables pickle-based deserialization.
- Installation, parser compatibility, and end-to-end performance need validation in a clean environment.

## Team

Developed collaboratively as a SDAIA capstone project.

- Afra Aloufi
- Amnah Albrahim
- Luluh Almogbil
