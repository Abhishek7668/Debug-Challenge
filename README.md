# Financial Document Analyzer - Debug Assignment

## Project Overview
A comprehensive financial document analysis system that processes corporate reports, financial statements, and investment documents using AI-powered analysis agents.

## Getting Started

### Install Required Libraries
```sh
pip install -r requirements.txt
```

## CrewAI Mode (AI Agents)

This project supports an optional **CrewAI-powered** mode. When enabled, the `/analyze` endpoint runs a real CrewAI `Crew` with multiple agents and tasks (Financial Analyst, Risk Analyst, Investment Research Assistant).

### 1) Install CrewAI dependencies (optional)

```sh
pip install -r requirements.crewai.txt
```

### 2) Configure `.env`

Copy `.env.example` to `.env` and add your API key (do **not** commit secrets):

- Set `USE_CREWAI=true`
- Set `MODEL` (default `openai/gpt-4o-mini`)
- Set one provider key, e.g. `OPENAI_API_KEY=...`

If `USE_CREWAI` is not enabled or no API key is provided, the API automatically falls back to **local deterministic mode**.

### Sample Document
The system analyzes financial documents like Tesla's Q2 2025 financial update.

**To add Tesla's financial document:**
1. Download the Tesla Q2 2025 update from: https://www.tesla.com/sites/default/files/downloads/TSLA-Q2-2025-Update.pdf
2. Save it as `data/sample.pdf` in the project directory
3. Or upload any financial PDF through the API endpoint

**Note:** Current `data/sample.pdf` is a placeholder - replace with actual Tesla financial document for proper testing.

## API Usage

- **Health check**  
  - **Endpoint**: `GET /`  
  - **Response**: `{"message": "Financial Document Analyzer API is running"}`  

- **Analyze financial document**  
  - **Endpoint**: `POST /analyze`  
  - **Form fields**:
    - `file`: PDF file (required)
    - `query`: Optional analysis question or context
  - **Response** (simplified):
    - `status`: `"success"` or `"error"`
    - `query`: Final query used for analysis
    - `file_processed`: Original filename
    - `analysis`: Structured JSON with:
      - `document_characters`
      - Per‑agent summaries and bullet points
      - A clear disclaimer that this is **not** financial advice

You can also explore and test the API via the built‑in docs at `http://127.0.0.1:8000/docs` once the server is running.

## Bugs Fixed (Debug Summary)

- **Dependency & setup issues**
  - Wrong install command in README (`requirement.txt`) → fixed to `requirements.txt`.
  - Conflicting and heavy dependencies around `crewai`, `opentelemetry`, `pandas`, `pillow` → replaced with a minimal, working set: `fastapi`, `uvicorn`, `pypdf`, `python-dotenv`.

- **Broken tools layer**
  - `tools.py` imported undefined `Pdf` and unused CrewAI tools → replaced with deterministic helpers:
    - `read_pdf_text(path)` using `pypdf.PdfReader`.
    - `basic_investment_highlights(...)` and `basic_risk_highlights(...)` for keyword‑based signals.

- **Unsafe / hallucination‑prone agents**
  - Original `agents.py` used `crewai.Agent` with prompts encouraging hallucinations, fake URLs, and non‑compliant advice.
  - Replaced with pure‑Python “agents” that:
    - Only use document text.
    - Return structured `AgentOutput` (name, summary, bullets).
    - Always include disclaimers and avoid giving personalized investment advice.

- **Task orchestration bugs**
  - Original `task.py` defined `crewai.Task` objects with vague, unsafe descriptions.
  - Now `analyze_financial_document(path, query)`:
    - Reads the PDF.
    - Calls the three agents (analysis, risk, investment considerations).
    - Returns a single structured JSON‑friendly dictionary.

- **API integration issues**
  - Original `main.py` tried to import and run a CrewAI `Crew` (which failed with missing packages and unsafe prompts).
  - Now `POST /analyze`:
    - Saves the uploaded PDF under `data/financial_document_<uuid>.pdf`.
    - Calls `task.analyze_financial_document(...)`.
    - Returns the multi‑agent analysis as JSON and cleans up the temporary file.

## Environment Variables

The current implementation does **not** call any external LLM or cloud APIs, so no API keys are required.  
The `.env` file can be left empty or used only for future extensions (for example, adding a real LLM or database connection string later).

## Output Storage

Uploaded PDFs are stored temporarily in the `data/` folder while being processed and are deleted after each request.  
Analysis results are **not** written to disk; they are returned directly in the API response as JSON.  
If you want persistent storage (e.g., saving each analysis under an `output/` directory or a database), you can extend `task.analyze_financial_document` to also write the returned dictionary to a file or DB.
