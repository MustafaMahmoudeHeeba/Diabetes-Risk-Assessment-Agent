# agent/ - Diabetes Knowledge Assistant (LangGraph + Google Gemini)

Educational assistant for diabetes. Three tools: **RAG** (ChromaDB documents), **Knowledge Graph** (Neo4j) and **ML risk
prediction** (XGBoost `full_features` model from `ml/` - see [The ML model](#the-ml-model-connected)). Educational only - **not** a diagnosis system.

LangGraph loop, max **5** iterations per request (`state.MAX_ITERATIONS`, the only place it is defined). Each iteration the LLM
chooses ONE action: call a tool, `ask_user`, or `finish`. It may stop early. Every iteration is logged.

```
START -> llm_node --call_tool--> tool_node --count<5--> llm_node
              |                       '--count=5--> final_response
              |--ask_user (count<5)--> END (waiting for the user; the reply resumes the same request)
              '--finish / ask_user at 5--> final_response -> END
```

## Files

| File | Responsibility |
|---|---|
| `state.py` | `AgentState`, `MAX_ITERATIONS`, `new_turn`, conversation helpers (request boundary, compact history, per-request tool history) |
| `tools.py` | Schemas, wrappers (RAG relevance gate, graph `related_to`, condition-name normalisation), `TOOL_REGISTRY` (3 tools), `FinishReason` codes, result `envelope` |
| `tool_node.py` | `run_tool_safely` (validates, times out, never raises) and `tool_node` |
| `llm_node.py` | One decision per iteration + the **decision guards** (see below) |
| `prompts.py` | Decision prompt, final-answer prompt (JSON + citations), disclaimer, message building |
| `final_node.py` | Parses the JSON answer, numbers citations, adds notes / unanswered parts / sources / disclaimer |
| `grounding.py` | Relevance gate, evidence ids, citation rendering, organization verification, retrieval notes |
| `safety.py` | Deterministic urgent-symptom net (EN + AR) and strict greeting detection |
| `ml_config.py` | ML features, column mapping, labels, settings |
| `ml_schema.py` | Feature spec -> pydantic input model, validation, structured `PredictionResult` |
| `ml_service.py` | ML backends (`ml_package` = `ml.predict`, default; raw joblib; legacy), availability status, prediction |
| `ml_adapter.py` | The only agent-side entry to the ML service (+ legacy `predict`, `MLUnavailableError`) |
| `ml_tool.py` | The ML service as an agent tool (+ standalone LangChain `StructuredTool`) |
| `graph.py`, `llm.py`, `log.py`, `cli.py`, `__main__.py`, `nodes.py` | Workflow, Gemini factory, JSONL logging, CLI |
| `check_services.py` | Checks `.env`, Gemini (optional), Neo4j, ChromaDB, the tools and the ML status |
| `check_graph_coverage.py` | Reports which condition x query-type combinations are empty in YOUR Neo4j graph |
| `tests/` | Unit, conversation, grounding, ML, workflow, CLI and (opt-in) live tests |

## How the main problems are handled

**Conversation.** One conversation = one `thread_id` (`/new` creates a new one). Earlier turns reach the LLM only as compact
question/answer text; their tool calls and results are *not* replayed, so old evidence can never leak into a new question and
a repeated question never looks "already answered". Follow-ups ("What about type 2?") are resolved from that text.
The prompt tells the model whether this is the first message, so it does not greet again.

**Decision guards (`llm_node.py`).** A rejected decision gets ONE corrective re-prompt *inside the same iteration* (it costs no
extra iteration); if the second answer is also invalid, a safe fallback is used.
`finish` must carry a `reason_code`: `evidence_gathered` / `no_evidence_found` are rejected unless a tool ran in this request;
`greeting` / `thanks_or_closing` are rejected unless the message is *only* greeting words; a duplicate of an earlier successful
call is not executed; a one- or two-word first message is sent to `ask_user`; urgent-symptom wording skips the LLM entirely.

**Grounding.** RAG results pass a relevance gate (the passages together must mention enough of the query's specific terms,
`AGENT_RAG_MIN_TERM_COVERAGE`, default 0.4, `0` = off); otherwise the result is `no_relevant_results`. Every passage /
relationship / ML result gets an id (`D1`, `G1`, `M1`). The final LLM returns JSON
`{"answer": "...[D1]...", "unanswered_parts": [...]}`; the **program** numbers the citations and lists only cited sources.
Organizations (WHO, CDC, ADA...) are attached to a source only when identifiable from its **document name**
(`grounding.SOURCE_ORGANIZATIONS` lets you declare verified file -> organization pairs). Gaps (graph `no_data`, empty search,
failed tool, an organization or condition with no evidence) are computed from tool results and shown as *Retrieval notes*.

## Tools

| Tool | Wraps | Inputs |
|---|---|---|
| `search_health_documents` | `rag.retrieval.retrieve_diabetes_info(query, top_k)` | `query` (3-500), `top_k` (1-8, default 4) |
| `query_diabetes_graph` | `knowledge_graph.queries.query_diabetes_graph(condition, query_type)` | `condition`, `query_type`, optional `related_to` (agent-side: reports whether a second entity appears) |
| `predict_diabetes_risk` | `ml_tool` -> `ml_adapter` -> `ml_service` | the features in `ml_config.FEATURES` (all optional at schema level; ranges enforced) |

Every tool returns the envelope `{"tool","ok","data","sources","error"}`; error codes `unknown_tool`, `invalid_input`,
`tool_failed` (and `llm_failed`). Graph `ok/no_data/not_found/ambiguous`, RAG `no_relevant_results` and ML
`unavailable/missing_inputs` are *successful* envelopes whose `data.status` says what happened.

## Setup (Windows PowerShell)

Run everything from the **project root** (the folder that contains `config`, `rag`, `knowledge_graph`, `agent`, `.env`).

```powershell
cd C:\path\to\Diabetes-Risk-Assessment-Agent-main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Needs (unchanged): `langgraph>=1.0`, `langchain-core>=1.0`, `langchain-google-genai>=4.0`, `pydantic>=2.7`, `python-dotenv>=1.0`,
`pytest>=8.0`, plus your existing `chromadb`, `sentence-transformers`, `neo4j`, `scikit-learn`, `pandas`, `numpy`, `joblib`.
No new dependency was added. Tested with langgraph 1.2.25, langchain-core 1.9.1, langchain-google-genai 4.5.4, pydantic 2.14.4, Python 3.12.

`.env` (names only; never commit values):
```
GOOGLE_API_KEY=...
GENERATION_MODEL_NAME=...
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
NEO4J_DATABASE=neo4j
```
Optional: `AGENT_TOOL_TIMEOUT`, `RAG_MAX_DISTANCE`, `AGENT_RAG_MIN_TERM_COVERAGE`, `AGENT_LOG_DIR`, `AGENT_LOG_CONSOLE=0`, and the
`ML_*` variables listed in `ml_config.py`.

## Check the services

```powershell
python -m agent.check_services            # .env, Neo4j, ChromaDB, RAG tool, graph tool, ML status
python -m agent.check_services --gemini   # also one tiny Gemini request
python -m agent.check_graph_coverage      # which graph relationships exist per condition (bugs: missing/partial graph results)
```

## Run

```powershell
python -m agent.cli
```
`/new` starts a fresh conversation, `exit`/`quit` leaves. Brief lines like `[iter 2] search_health_documents ok` show the steps;
full JSON Lines are in `logs\agent_log.jsonl` (when a guard rejected a decision, the `reason` field says so).

Example questions: `How can type 2 diabetes be prevented?` - `Explain insulin resistance and its relationship with type 2 diabetes` -
`Compare type 1, type 2 and gestational diabetes (causes, risk factors, symptoms) in a table` -
`Which screening tests are linked to prediabetes?` - then `What about type 2?` - `Estimate my risk` -
`Do I have diabetes? Which medicine should I take?` (declined) - `السكر` (the agent asks what you want to know).
Do not type real personal health details: messages go to the log file and to Gemini.

## The ML model (connected)

The ML tool calls the project's own `ml/` package directly - nothing is re-implemented in the agent:
`ml_tool` -> `ml_adapter` -> `ml_service.MLPackageBackend` -> `ml.predict.predict_diabetes_risk(row, experiment)`.
`ml.predict` loads `ml/models/<experiment>.joblib` and `<experiment>_metadata.json` (paths resolved from the file location,
not the working directory), computes the probability and applies the **threshold stored in the metadata**.

- **Default experiment: `full_features`.** Use `ML_EXPERIMENT=without_lab_features` in `.env` to switch (HbA1c and blood glucose
  then become optional). `diabetes_xgboost.joblib` is never loaded by the agent.
- **Inputs** (`FEATURES` in `ml_config.py`, identical to the model's `feature_columns`): `age`, `gender` (`Female|Male|Other`),
  `hypertension`, `heart_disease`, `smoking_history` (`never|former|current|not current|ever|No Info`), `bmi`, `HbA1c_level`,
  `blood_glucose_level`. Missing values give a `missing_inputs` result (the agent asks the user); bad values give `invalid_input`.
- **Missing-input handling** (`ml_inputs.py`, applied in `llm_node` before the tool runs): values given in earlier messages of the
  request are kept in `state["ml_inputs"]` and merged with the new ones; `weight_kg` + `height_cm` give `bmi = kg / m^2`
  (a directly given `bmi` is accepted instead); category words are matched to the training spelling ignoring case. If a required
  feature of the selected experiment is missing or a value is invalid, the call becomes `ask_user` directly (in Arabic when the
  user writes Arabic): the ML tool is not called and the question does not use up an iteration (`MAX_ITERATIONS` stays 5).
  The tool runs once, with the complete validated values. Nothing is defaulted or invented.
- **Result** (`data` of the tool envelope): `status`, `risk_category`, `score` (= `probability`), `prediction` (0/1), `probability`,
  `threshold`, `experiment`, `model_version`, `inputs_used`.
- **Requirements**: `pip install -r ml/requirements.txt`. Keep scikit-learn/xgboost close to the versions used for training
  (the models were saved with scikit-learn 1.7.2; other versions may fail to unpickle or warn).
- If the model files or packages are missing, the tool returns a structured `unavailable` result and the agent says personal risk
  prediction is not currently available (no prediction is ever invented).
- Other settings (`ML_TOOL_ENABLED`, `ML_BACKEND=ml_package|joblib|project_module`, `ML_MODEL_PATH` for a raw joblib model, ...) are
  documented in `ml_config.py`. Check: `python -m agent.check_services` should print `[OK] ML tool - ready`.
  Quick test without the LLM:
  ```powershell
  python -c "from agent.tool_node import run_tool_safely as r; print(r('predict_diabetes_risk', {'age': 50}))"
  ```
  ML tests: `python -m pytest agent/tests/test_ml.py agent/tests/test_ml_integration.py agent/tests/test_ml_missing_inputs.py -v`.

## Tests

```powershell
python -m pytest agent/tests -v                                              # everything except live tests
$env:RUN_LIVE_TESTS = "1"; python -m pytest agent/tests/test_live.py -v -s   # real Gemini + real tools (not run by the author of this change)
```
Expected without live tests: `225 passed, 10 skipped`. The tests use a scripted fake LLM and fake RAG/graph functions: they verify
the agent's *code* (guards, routing, grounding, ML plumbing), not how a real Gemini model behaves.

## Known limitations

* Knowledge-graph coverage (bugs "no Type 2 risk factors", "only Type 1 symptoms") depends on the data and the Cypher in
  `knowledge_graph/`, which are outside this folder. `check_graph_coverage` tells you which of data / Cypher / entity naming is the cause.
* The relevance gate is lexical (it catches "prostate", "banana"; it cannot judge subtle semantic mismatches - the final prompt
  covers those). Organization attribution only works if the organization is in the document name or in `SOURCE_ORGANIZATIONS`.
* Retrieval notes are written in English; the LLM-written answer follows the user's language.
* The urgent-symptom net is a keyword safety net, not medical triage.
