# Diabetes Risk Assessment Assistant

An agentic AI application that provides **educational** diabetes risk assessment and information.

> **Medical disclaimer:** This application is educational only. It does not diagnose diabetes, prescribe treatment, or replace professional medical advice. Consult a qualified healthcare professional for any medical concern.

## Purpose and scope
A local LLM agent decides which of three independent tools to call - an ML risk classifier, a ChromaDB document retriever, and a Neo4j knowledge graph - and writes a response based only on their outputs. This repository is the **starter structure**; the components are not implemented yet.

## Technology stack
Python - Streamlit (GUI) - LangGraph (orchestration) - LangChain / `langchain-ollama` - **Ollama** (local LLM) - scikit-learn - ChromaDB - Neo4j - Pandas/NumPy - Git/GitHub.
No paid cloud LLM APIs and no separate REST backend.

## Architecture
```
Streamlit app --(direct Python call)--> run_agent (LangGraph + Ollama LLM)
                                          |-- predict_diabetes_risk   (ml/)
                                          |-- retrieve_diabetes_info  (rag/, ChromaDB)
                                          '-- query_diabetes_graph    (knowledge_graph/, Neo4j)
```
The agent runs at most 5 iterations, selects tools dynamically, asks for missing information, and logs every step. Contracts: see [Interface contracts](#interface-contracts).

## Interface contracts
These contracts are shared by all components. Stubs exist in the listed modules and raise `NotImplementedError` until implemented. Do not change a signature or output shape without team agreement (update this section in the same PR).

Every tool function returns a `dict` and **never raises** to its caller; failures are returned as errors:

```python
# success
{"status": "ok", "tool": "<ml|rag|graph>", "data": {...}, "error": None}
# failure
{"status": "error", "tool": "<ml|rag|graph>", "data": None,
 "error": {"code": "<ERROR_CODE>", "message": "<human-readable>", "details": {...}}}
```

| Error code | Meaning |
|---|---|
| `INVALID_INPUT` | Wrong type, value or range |
| `MISSING_FIELDS` | Required inputs absent (`details.missing_fields` lists them) |
| `MODEL_NOT_FOUND` | ML model file not trained/saved |
| `VECTOR_DB_UNAVAILABLE` | ChromaDB not populated or unreadable |
| `NO_RESULTS` | Valid query, nothing found |
| `GRAPH_UNAVAILABLE` | Neo4j unreachable or auth failed |
| `UNKNOWN_QUERY_TYPE` | `query_type` not supported |
| `OLLAMA_UNAVAILABLE` | Ollama server unreachable (agent only) |
| `OLLAMA_MODEL_MISSING` | Configured model not pulled (agent only) |
| `OLLAMA_TIMEOUT` | LLM request timed out (agent only) |
| `INTERNAL_ERROR` | Unexpected failure |

### `predict_diabetes_risk(input_data)` - `ml/predict.py`
Predicts a diabetes-related risk category. `input_data: dict` uses the CDC Diabetes Health Indicators features (e.g. `HighBP, HighChol, CholCheck, BMI, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity, Fruits, Veggies, HvyAlcoholConsump, AnyHealthcare, NoDocbcCost, GenHlth, MentHlth, PhysHlth, DiffWalk, Sex, Age, Education, Income`); the final list and ranges are confirmed from the CSV and documented in `ml/README.md`.
```python
{"status": "ok", "tool": "ml",
 "data": {"risk_category": str, "risk_probability": float | None,
          "class_probabilities": dict, "input_used": dict},
 "error": None}
```
Errors: `MISSING_FIELDS`, `INVALID_INPUT`, `MODEL_NOT_FOUND`, `INTERNAL_ERROR`.

### `retrieve_diabetes_info(query)` - `rag/retrieval.py`
Semantic retrieval from ChromaDB. `query: str` (non-empty), optional `top_k: int = 5`.
```python
{"status": "ok", "tool": "rag",
 "data": {"query": str,
          "results": [{"content": str, "source": str, "page": int | None,
                       "chunk_id": str, "score": float}]},
 "error": None}
```
Errors: `INVALID_INPUT`, `VECTOR_DB_UNAVAILABLE`, `NO_RESULTS`, `INTERNAL_ERROR`.

### `query_diabetes_graph(condition, query_type)` - `knowledge_graph/queries.py`
Returns relationships from Neo4j. `condition: str`; `query_type: str` (allowed values are defined from the Neo4j specification, suggested: `symptoms`, `risk_factors`, `screening_tests`, `related_conditions`, and listed in `knowledge_graph/README.md`).
```python
{"status": "ok", "tool": "graph",
 "data": {"condition": str, "query_type": str,
          "nodes": [{"id": str, "label": str, "name": str}],
          "relationships": [{"source": str, "type": str, "target": str}]},
 "error": None}
```
Errors: `INVALID_INPUT`, `UNKNOWN_QUERY_TYPE`, `NO_RESULTS`, `GRAPH_UNAVAILABLE`, `INTERNAL_ERROR`.

### `run_agent(user_input)` - `agent/graph.py`
Runs the LangGraph agent (Ollama LLM, dynamic tool use) for one user turn. `user_input: str`; optional `session_state: dict | None` (conversation history and collected indicators, supplied by the GUI).
```python
{"status": "ok",
 "final_response": str,
 "needs_more_info": bool, "missing_fields": [str],
 "tools_used": [str],            # subset of "ml", "rag", "graph"
 "tool_results": {"ml": dict | None, "rag": dict | None, "graph": dict | None},
 "iterations": int,              # max 5
 "disclaimer": str,
 "session_state": dict,
 "error": None}
```
On failure: `status: "error"` with a safe user-facing `final_response`; codes `INVALID_INPUT`, `OLLAMA_UNAVAILABLE`, `OLLAMA_MODEL_MISSING`, `OLLAMA_TIMEOUT`, `INTERNAL_ERROR`. Tool errors appear in `tool_results` and the agent never invents results for a failed tool.

Integration rules: tools return structured data only; tools do not import Ollama or each other; the GUI only calls `run_agent` and reads `tool_results` for its display panels.

## Folder overview
| Folder | Purpose |
|---|---|
| `app/` | Streamlit GUI |
| `agent/` | LangGraph agent |
| `ml/` | ML model |
| `rag/` | ChromaDB retrieval |
| `knowledge_graph/`, `neo4j/` | Neo4j graph and data |
| `config/` | Settings, Ollama config |
| `data/` | Datasets and PDFs (added manually) |
| `tests/`, `logs/` | Tests, logs |

Data to add manually: CDC Diabetes Health Indicators CSV -> `data/ml/`; PDFs -> `data/rag/documents/`; `nodes.csv`, `relationships.csv`, `Neo4j_Implementation_Specification.pdf` -> `neo4j/data/`.

## Prerequisites
Python 3.10+, Git, Ollama, Neo4j (Desktop or Community Server).

## Python environment
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ollama setup
1. Install Ollama from https://ollama.com/download.
2. Pull a model that **supports tool calling** (check the model's page at https://ollama.com/library):
   ```bash
   ollama pull <your_model_name>
   ```
3. Make sure Ollama is running (`ollama serve`, or the desktop app), then test: `ollama run <your_model_name>`.
4. Nothing is bundled in this repository; each member installs the model locally.

Planned error handling: server unreachable, model not pulled, and request timeout.

## Configure `.env`
```bash
cp .env.example .env     # then edit values
```
Set `OLLAMA_BASE_URL`, `OLLAMA_MODEL` and the `NEO4J_*` values. Never commit `.env`.

## Start Neo4j
Start a local Neo4j instance (Neo4j Desktop or Community Server), set the password, and put the URI/credentials in `.env`. Docker is optional:
```bash
# placeholder - adjust to your setup
docker run --name diabetes-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=<user>/<password> neo4j:5
```

## Run the app (future)
```bash
streamlit run app/streamlit_app.py
```

## Team responsibilities
1. **Member 1** - ML (`ml/`)
2. **Member 2** - RAG / ChromaDB (`rag/`)
3. **Member 3** - Neo4j (`knowledge_graph/`, `neo4j/`)
4. **Member 4** - Agent / LangGraph / Ollama config (`agent/`, `config/ollama.py`)
5. **Member 5** - Streamlit GUI, integration, testing (`app/`)

Workflow: `CONTRIBUTING.md`.

## Testing
```bash
pytest                 # all tests
pytest tests/test_ml   # one component
```
Each tool must be testable without Ollama.
