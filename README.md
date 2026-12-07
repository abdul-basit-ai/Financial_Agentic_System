<div align="center">

# Ledger · Financial Agentic System

**Ask a question about an annual report and trace the answer to the cells on the page.**

[![CI on main](https://github.com/abdul-basit-ai/Financial_Agentic_System/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/abdul-basit-ai/Financial_Agentic_System/actions/workflows/ci.yml?query=branch%3Amain)
[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%E2%80%933.12-257DE0)](pyproject.toml)
[![Workspace built with Streamlit](https://img.shields.io/badge/Workspace-Streamlit-007D6E)](ui/app.py)

[How it works](#how-ledger-reads-a-filing) · [Worked example](#a-calculation-you-can-check) · [FinQA results](#what-the-finqa-run-found) · [Run locally](#run-locally)

</div>

## Why the source cell matters

A filing can report revenue for several years on the same row, with the unit printed once above the table. Read the correct row and the wrong year, and the arithmetic can still look convincing. To check a percentage change, a reader needs both source cells, the reporting scale and the year used as the denominator.

Ledger lets you select English-language annual reports or SEC filings and ask a question across those PDFs. It keeps the page and table labels with each number. When it can establish the inputs, the answer includes the calculation and citations. An ambiguous match produces an explanation of the evidence gap. [Evidence fields](agent/documents/models.py) · [Answer checks](agent/documents/reasoning.py)

## How Ledger reads a filing

The Streamlit workspace sends the PDF to an authenticated API. A background worker extracts native text and tables, using English OCR for scans. A table cell carries its raw value, normalized amount and available row, column, period and currency. For scanned tables, the parser checks the table geometry and agreement between OCR passes before accepting the cells. [Worker](agent/worker.py) · [Parser tests](tests/test_document_parser.py)

![A filing moves from the upload queue to page and cell extraction. A question about selected reports produces a cited answer or an explanation of insufficient evidence.](docs/assets/filing-evidence-path.svg)

*Figure 1. Uploading prepares the evidence. Asking a question retrieves evidence from the selected reports and checks that the proposed operation or quotation fits the source.* [PDF parser](agent/documents/parser.py) · [Document reasoning](agent/documents/reasoning.py)

## A calculation you can check

> What was the percentage change in revenue from 2022 to 2023?

In a synthetic statement on page 4, revenue rises from **USD 8 million** to **USD 10 million**. The increase of USD 2 million is **25% of the starting value**. Asking the question in reverse makes 2023 the starting year. The same two cells then give a 20% decrease.

![Synthetic revenue is 8 million dollars in 2022 and 10 million in 2023. Forward change is 25 percent and reverse change is minus 20 percent.](docs/assets/revenue-change.svg)

*Figure 2. The test checks both answers. It also asks the forward question with the operands reversed and expects an insufficient-evidence result.* [Fixture and assertions](tests/test_document_reasoning.py#L121-L137)

## What the FinQA run found

The repository also contains a LangGraph research agent evaluated on FinQA questions about filing excerpts. On **20 October 2026**, an earlier configuration recorded **51% execution accuracy** and **32% program accuracy** on the first 100 normalized development records. Planning accounted for 39 of the 49 errors. Accuracy on real uploaded filings remains unmeasured. [Archived run report](eval_results/live_benchmark_report_2026-10-20.md) · [Evaluation guide](evaluation/README.md)

![A 100-square chart shows the archived run's 51 correct answers, 39 planning errors, 9 retrieval misses and 1 synthesis hallucination.](docs/assets/finqa-error-profile.svg)

*Figure 3. Each square represents one question. The archived report assigns each outcome to a single category using that run’s scoring rules.* [Failure attribution](eval_results/live_benchmark_report_2026-10-20.md#failure-attribution)

To benchmark today’s research graph, pin the model configuration and retrieval index snapshot. The runner supports a **known-record** experiment that supplies the FinQA record ID and an **open-corpus** experiment that requires finding the source. It records the scope, model names and data hashes in a run manifest. [Benchmark procedure](evaluation/README.md#run-a-benchmark) · [Research graph](agent/graph.py)

## Run locally

With Docker Compose installed, copy the example configuration from the repository root.

```bash
cp .env.example .env
```

Set `FINAGENT_API_TOKEN` to a unique local token and `FINAGENT_DISABLE_LLM=1` for offline reasoning. Start the API, worker and workspace together.

```bash
docker compose up --build
```

Open the workspace, enter your token, upload a PDF and wait for its status to become ready. Select that report in the sidebar and ask about a named metric and reporting period. The default local stack uses SQLite, filesystem storage and English OCR. [Open local workspace](http://127.0.0.1:8501) · [Compose services](docker-compose.yml) · [Environment settings](.env.example)

### Reproduce the worked example

With `uv` and Python 3.11 installed, run the focused reasoning test from the repository root. It constructs the two evidence cells directly and checks the direction of the calculation.

```bash
uv sync --locked --extra dev
uv run pytest -q tests/test_document_reasoning.py::test_time_direction_and_distinct_denominator_for_change
```

Run `uv run pytest -q` for the full suite. The offline graph regression uses deterministic providers and fixture evidence. Run it with `uv run python -m evaluation.run_regression`. [Regression harness](evaluation/run_regression.py) · [CI workflow](.github/workflows/ci.yml)

<details>
<summary><strong>Run the workspace from source</strong></summary>

Install Tesseract with English language data, prepare the same `.env` and install the locked dependencies above. Start the API with its embedded worker, then start Streamlit in a second terminal.

```bash
uv run --env-file .env uvicorn agent.server.app:app --host 127.0.0.1 --port 8000
```

```bash
uv run streamlit run ui/app.py --server.port 8501
```

For a separate worker, set `FINAGENT_EMBEDDED_WORKER=0`, restart the API and run `uv run --env-file .env python -m agent.worker`. [API routes](api/README.md) · [Workspace controls](ui/README.md)

</details>

<details>
<summary><strong>Model and deployment options</strong></summary>

- A configured model provider may receive filing excerpts. `OPENAI_MODEL` sets the fallback, while `DOCUMENT_REASONING_MODEL` and `PLANNER_MODEL` can override individual tasks. Remote tracing is opt-in. [Configuration](.env.example)
- The Supabase example uses Auth, a private `financial-reports` bucket and Postgres. Keep the database and provider credentials with the backend. A staging deployment and recovery exercise are still pending. [Schema](supabase/schema.sql) · [Deployment configuration](docker-compose.prod.yml)
- Kubernetes manifests require a cluster image, domain, TLS issuer and External Secrets setup. The earlier AWS Terraform prototype is archived. [Manifests](k8s/) · [Infrastructure status](infra/README.md)

</details>

## Open evaluation questions

- **Can readers verify real filing answers?** A labeled set of filing questions with verified pages and cells would support measuring numerical correctness, citation accuracy and appropriate abstention.
- **How much does providing the record ID help?** Running the known-record and open-corpus experiments on identical questions and an immutable index would quantify the effect.
- **Can the hosted service recover interrupted work?** Staging tests against Supabase can extend the existing local coverage for job leases, worker restarts and stale workers. [Worker persistence tests](tests/test_worker_persistence.py)

The checked-in FinQA dataset has its own license. A license for the repository’s application code has yet to be selected. [FinQA license](data/raw/FinQA-main/LICENSE)
