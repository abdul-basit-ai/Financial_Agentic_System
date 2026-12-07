<div align="center">

# Ledger · Financial Agentic System

![Ledger filing research workspace](docs/assets/ledger-overview.svg)

</div>

> **Problem.** How do you answer a question about a financial filing and verify that the number came from the right page, reporting period, and unit?
>
> **Answer.** Ledger extracts text and table cells from selected English-language PDFs. It returns an answer with source citations and the calculation when the evidence supports one. If the values or units are ambiguous, it explains what it could not establish.

<div align="center">

[![CI on main](https://github.com/abdul-basit-ai/Financial_Agentic_System/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/abdul-basit-ai/Financial_Agentic_System/actions/workflows/ci.yml?query=branch%3Amain)

</div>

<div align="center">

[Worked example](#a-calculation-you-can-check) · [Architecture](#how-a-question-travels) · [Run locally](#run-locally) · [Evaluation](#what-the-tests-measure) · [Continuing work](#continuing-work)

</div>

## A calculation you can check

> **What was the percentage change in revenue from 2022 to 2023?**

| Evidence from the test fixture | 2022 | 2023 |
| :--- | ---: | ---: |
| Revenue, USD millions · page 4 | 8 | 10 |

**Revenue increased 25%.** The calculation uses 2022 revenue as the denominator. `(10 − 8) ÷ 8 × 100 = 25%`. The checked-in test uses synthetic cells from page 4 and verifies that the reasoning code rejects operands supplied in reverse order. [Inspect the test](tests/test_document_reasoning.py#L121-L137)

After installing the development dependencies below, you can rerun this example by itself.

```bash
uv run pytest -q tests/test_document_reasoning.py::test_time_direction_and_distinct_denominator_for_change
```

## How a question travels

```mermaid
flowchart TD
    U["Streamlit workspace"] --> A["Authenticated FastAPI"]
    A --> W["Durable worker"]
    W -->|PDF upload| P["Extract text and tables, use English OCR for scans"]
    P --> E["Evidence with document, page and table references"]
    W -->|Question about selected reports| D["Document reasoning"]
    E --> D
    D --> R["Cited answer and calculation, or insufficient evidence"]
    W -->|Query without selected reports| G["LangGraph research agent"]
    G --> H["Graph result or checkpoint for review"]
    classDef intake fill:#17334a,color:#ffffff,stroke:#17334a
    classDef filing fill:#dff5e9,color:#10382a,stroke:#388269
    classDef research fill:#edf0fb,color:#22294c,stroke:#6675aa
    class U,A,W intake
    class P,E,D,R filing
    class G,H research
```

| Path | How it works | Where to look |
| --- | --- | --- |
| Filing workspace | Select processed reports in the UI. The worker ranks their evidence by term overlap and period, then checks the proposed calculation or quotation against the source. Citations can include a page, row, column, and quoted text. | [Workspace](ui/app.py) · [Worker routing](agent/worker.py) · [PDF parsing](agent/documents/parser.py) · [Answer checks](agent/documents/reasoning.py) |
| FinQA experiments | The benchmark runner invokes the research graph on financial questions. This path has planning, graph and vector retrieval tools, and evidence-linked arithmetic. The graph also supports a review checkpoint when an analysis requests one. | [Graph](agent/graph.py) · [Retrieval tools](agent/tools/) · [Evaluation runner](evaluation/runner.py) |

## Run locally

**With Docker Compose.** Copy the example environment and set `FINAGENT_API_TOKEN` to a unique local token. For a first run with offline reasoning, set `FINAGENT_DISABLE_LLM=1` in `.env`. The local stack uses SQLite and filesystem storage. The image includes Tesseract English OCR. [Environment settings](.env.example)

```bash
cp .env.example .env
```

After editing `.env`, start the services.

```bash
docker compose up --build
```

Open the workspace, enter the token, and upload an English-language filing. Once it is ready, select it in the sidebar and ask about a named metric and reporting period. The default upload limits are 20 MiB and 1,000 pages per PDF. [Open local workspace](http://127.0.0.1:8501)

<details>
<summary><strong>Run from source with Python 3.11</strong></summary>

Install `uv` and Tesseract with English language data. With the same `.env` prepared, start the API and embedded worker from the repository root.

```bash
uv sync --locked --extra dev
uv run --env-file .env uvicorn agent.server.app:app --host 127.0.0.1 --port 8000
```

Start the UI in a second terminal and enter the local token in its sidebar.

```bash
uv run streamlit run ui/app.py --server.port 8501
```

To start a separate worker, set `FINAGENT_EMBEDDED_WORKER=0` in `.env`, restart the API, and run `uv run --env-file .env python -m agent.worker`. [API routes](api/README.md) · [Workspace controls](ui/README.md)

</details>

<details>
<summary><strong>Model settings and deployment examples</strong></summary>

- **Models.** Local deterministic reasoning can run without a provider key. Set `FINAGENT_DISABLE_LLM=1` to force offline behavior. A configured provider may receive filing excerpts. `OPENAI_MODEL` sets the fallback, and task overrides include `DOCUMENT_REASONING_MODEL` and `PLANNER_MODEL`. Remote tracing is opt-in. [Environment settings](.env.example)
- **Supabase.** Enable a sign-in method and apply the application schema manually. Configure `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `SUPABASE_SECRET_KEY` and `DATABASE_URL` for the backend. The example uses Supabase Auth, a private `financial-reports` bucket, and Postgres checkpoints. Keep database and provider credentials on the API and worker. [SQL schema](supabase/schema.sql) · [Supabase Compose example](docker-compose.prod.yml)
- **Kubernetes.** The reference manifests require an image, domain, TLS issuer, and External Secrets configuration for your cluster. Production rollout, backup and recovery, and load validation remain open. The AWS Terraform prototype is archived. [Manifests](k8s/) · [Infrastructure status](infra/README.md)

</details>

## What the tests measure

| Evidence | What it tells you |
| --- | --- |
| [Filing reasoning tests](tests/test_document_reasoning.py) and [parser tests](tests/test_document_parser.py) | Check reporting periods, units, and source references. For scanned-table arithmetic, the tests require verified table geometry. |
| [Worker persistence tests](tests/test_worker_persistence.py) | Exercise job claims, expired leases, recovery after restart, and stale-worker handling. |
| [Offline graph regression](evaluation/run_regression.py) | Runs the candidate graph with deterministic providers and fixture evidence. FinQA accuracy requires a separately versioned corpus run. |
| [FinQA evaluation guide](evaluation/README.md) | Explains how to interpret the research benchmarks. Historical scores used earlier configurations and scoring rules. Accuracy across real uploaded filings remains unmeasured. |

Run the automated checks from a development installation.

```bash
uv run pytest -q
uv run python -m evaluation.run_regression
```

The checked-in FinQA dataset has its own license. A license for the repository's application code has yet to be selected. [FinQA license](data/raw/FinQA-main/LICENSE)

The [historical architecture draft](docs/paper/main.tex) describes a proposed hybrid research system. Its proposed retrieval comparisons remain open experiments.

The CI workflow also defines lint, formatting, typing, dependency, packaging, and image-build checks. [Workflow](.github/workflows/ci.yml)

## Continuing work

- **Measure filing-answer quality.** Build a set of real filing questions with verified pages, cells, and answers. Report citation accuracy, numerical accuracy, and how often the system correctly declines an ambiguous question.
- **Publish a fresh FinQA baseline.** Record the candidate revision, retrieval corpus, model settings, and run manifest. Report known-record and open-corpus retrieval separately.
- **Verify deployment and recovery.** Exercise the API and worker against a staging Supabase setup, including interrupted jobs, storage recovery, and concurrent uploads. Publish the conditions and results before making reliability claims.
