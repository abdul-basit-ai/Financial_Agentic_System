# FinQA evaluation

The FinQA harness runs the financial reasoning graph on questions about filing excerpts. An uploaded PDF takes a different path through the worker. To inspect how the application verifies citations, periods and units for uploaded reports, see the [document reasoning tests](../tests/test_document_reasoning.py).

| Question | How to check it |
| --- | --- |
| Does the current graph handle the offline regression cases? | Run `uv run python -m evaluation.run_regression`. This executes the graph with fixture evidence and deterministic providers. |
| Can the graph answer a question when given the source record ID? | Run a fresh benchmark with `--scope known-record`. Retrieval receives the FinQA record ID. |
| Can the graph find the evidence without being given the record ID? | Run a separate benchmark with `--scope open-corpus`. Use the same questions and index snapshot to compare the two scopes. |
| How would today's scorer grade a past run? | Use `--mode score-replay` with matching normalized records and saved states. Replay evaluates the stored answers. |

## Run a benchmark

From the repository root, prepare the [normalized FinQA data](../data/README.md) and configure the graph and vector retrieval services for the index snapshot you want to measure. Set `FINQA_CORPUS_ID` in your shell to the immutable identifier for that snapshot. Choose a new output directory for each run.

```bash
uv run python -m evaluation.runner \
  --scope known-record \
  --corpus-id "${FINQA_CORPUS_ID:?Set the retrieval index snapshot ID}" \
  --output-dir eval_results/known-record-run-01
```

The [runner](runner.py) records the data and code hashes, model names, scope and corpus ID in `run_manifest.json`. Inspect the per-record results with the summary. Displayed-answer correctness, program execution, and retrieval quality measure different parts of the graph.

## Historical results

The checked-in [100-record report](../eval_results/benchmark_report.md) and [October 20 comparison](../eval_results/live_benchmark_report_2026-10-20.md) describe earlier runs on FinQA development data. The [smoke run](../eval_results/accuracy_plan_smoke_2026-10-20.md) used only five records. These reports document earlier experiments. Current accuracy requires a fresh run with a recorded scope, index snapshot and scoring version.
