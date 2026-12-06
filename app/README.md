# Diabetes Risk Assessment Assistant: Streamlit GUI

A standalone, modular Streamlit front end for the LangGraph diabetes agent. It talks to the agent through **one
interface file** and contains no medical, ML, RAG or Neo4j logic.

> This application is an educational and informational tool. It does not provide medical diagnosis or replace
> professional medical advice. Always consult a qualified healthcare professional for medical decisions.

---

## 1. Project overview

| | |
|---|---|
| Pages | Home, AI Assistant (chat + execution monitor), Risk Assessment, About Project |
| Backend contract | `run_agent(user_text, thread_id, is_reply) -> {status, message, iterations, limit_reached}` |
| Default mode | **Not connected.** The GUI runs, but never invents an answer, tool call or risk value |
| Connected mode | `GUI_BACKEND=langgraph` calls the real `agent.graph.run_agent` |

## 2. GUI architecture

```
 streamlit_app.py  (router, CSS, page config)
        |
        +-- components/sidebar.py ----------+
        +-- views/home|chat|risk|about.py   |   read/write
        |        |                          +-- session_state.py  (st.session_state helpers)
        |        +-- components/chat_interface.py
        |        +-- components/execution_monitor.py
        |        +-- components/message_components.py
        v
 integration/agent_interface.py     <- the ONLY door to the backend
        |   validate input -> backend.run() -> normalize_response() -> AgentResponse
        v
 integration/langgraph_backend.py   (optional, lazy)  ->  agent.graph.run_agent(...)
```

Design rules that are enforced in code (and by tests):

* Optional fields (`tools_used`, `tool_history`) stay `None` when the backend does not send them. The monitor then
  shows **"Not available from backend"**. An *explicitly empty* list is shown differently ("no tools were called").
* A "not connected" or error message is shown as a notice, never as an assistant bubble.
* Every string from the user or backend is rendered with `st.markdown` (HTML-escaped) or `html.escape`.
* Nothing is written to disk and nothing is logged by the GUI. Exceptions are reduced to their type name.

## 3. Folder structure

```
gui_output/
├── streamlit_app.py            entry point
├── gui_config.py               constants, texts, suggested questions, labels
├── session_state.py            session helpers (work on a plain dict, so they are unit-testable)
├── requirements.txt
├── README.md
├── .streamlit/config.toml      light theme (copy to the project root, see section 6)
├── integration/
│   ├── agent_interface.py      contract, normalization, validation, placeholder backend
│   └── langgraph_backend.py    ready adapter for agent.graph.run_agent (lazy imports)
├── components/
│   ├── sidebar.py              brand, navigation, new conversation, disclaimer, status
│   ├── chat_interface.py       suggestions, history, loading state, chat input
│   ├── execution_monitor.py    status, iterations, tools, history, timeline
│   ├── message_components.py   notices, disclaimer, badges, chat bubbles
│   └── icons.py                inline SVG logo, hero line and icons
├── views/                      home.py, chat.py, risk.py, about.py
├── styles/custom.css
├── assets/README.md
└── tests_gui/                  pytest suite (no backend needed)
```

### Three deliberate differences from the requested layout

| Requested | Used | Why |
|---|---|---|
| `config.py` | `gui_config.py` | Your project has a `config/` package. A `config.py` beside `streamlit_app.py` would shadow it and break `from config import settings` inside the agent, RAG and graph modules. |
| `pages/` | `views/` | A folder named `pages/` next to the entry script makes Streamlit auto-create its own navigation and treat every file as a separate app. |
| `tests/` | `tests_gui/` | Avoids a name clash with your existing `tests/` folder. |
| (extra) `risk.py`, `session_state.py`, `icons.py`, `langgraph_backend.py` | | Optional risk section, testable state logic, artwork, ready adapter. |

## 4. Required dependencies

GUI only: `streamlit>=1.50` (plus `pytest` for the tests). No Plotly: there is no real numeric data worth charting.
The agent's own dependencies stay in the project's `requirements.txt`.

## 5. Installation

```powershell
cd C:\path\to\gui_output
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 6. Run the GUI independently (no backend)

```powershell
cd C:\path\to\gui_output
streamlit run streamlit_app.py
```

Expected in this mode: pages render; the sidebar says **Not connected**; sending a message shows a
"Backend not connected" notice; the monitor shows no execution data; the Risk page shows a placeholder.

Run the tests:

```powershell
python -m pytest tests_gui -q
```

The light theme: copy `.streamlit/config.toml` to the folder you launch Streamlit from (for the project: the project
root). Without it the CSS still styles the app, but dark-mode systems may mix themes.

## 7. Agent integration architecture

`agent_interface.py` defines three things a backend needs (the `AgentBackend` protocol):

```python
name: str
capabilities: BackendCapabilities          # connected, tool_metadata, service_status, ml_via_chat
def run(user_text, thread_id, is_reply=False) -> Mapping     # the four guaranteed fields (+ optional extras)
def get_service_status() -> Sequence[ServiceStatus] | None   # None if you cannot report real status
```

`call_agent()` validates the text, calls `backend.run()`, measures the response time, and returns a normalized
`AgentResponse`. It never raises. The backend is chosen by `get_backend()`:

* `GUI_BACKEND` unset or `placeholder` -> `PlaceholderBackend` (clearly marked, produces no answers).
* `GUI_BACKEND=langgraph` -> `integration/langgraph_backend.py`. If it cannot load, the placeholder is used and the
  sidebar explains why.
* `set_backend(MyBackend())` -> your own adapter.

### Conversation rules the GUI follows

* One `thread_id` (a `uuid4().hex`, same as `agent/cli.py`) per conversation, kept until **New conversation**.
* `is_reply=True` is sent **only** when the previous response had `status == "waiting_for_user"`. This is how the agent
  resumes a question it asked (for example when the ML tool needs more values). The chat box placeholder changes to
  "Reply to the assistant's question…" in that state.
* New conversation: new thread id, empty chat, empty monitor. Old backend threads are not touched or deleted.

## 8. Connect the GUI to your existing `run_agent()` (exact steps)

Your project already has `app/streamlit_app.py` (a stub), `app/pages/.gitkeep` and `app/components/.gitkeep`.

1. **Copy the files.** Copy the *contents* of `gui_output/` into `app/` of your project and overwrite the stub
   `streamlit_app.py`. Delete `app/pages/` (Streamlit would auto-detect it). Keep `app/__init__.py` if you like; it is harmless.
   Copy `gui_output/.streamlit/config.toml` to `<project root>/.streamlit/config.toml`.
2. **Install Streamlit** in the project's environment: `pip install "streamlit>=1.50"`.
3. **Check `.env`** exists in the project root (`GOOGLE_API_KEY`, `GENERATION_MODEL_NAME`, `NEO4J_*`). The GUI never reads or shows these.
4. **Start from the project root** with the backend selected:

   ```powershell
   cd C:\path\to\Diabetes-Risk-Assessment-Agent-main
   $env:GUI_BACKEND = "langgraph"
   streamlit run app/streamlit_app.py
   ```
5. **Verify.** The sidebar should say **Adapter loaded**. Click **Check services** to run the same checks as
   `python -m agent.check_services` (Neo4j, ChromaDB, ML model, API key present). Then ask a question.
6. If the sidebar says **Not connected** and shows a reason, you launched from the wrong folder or an import failed. Set
   `DIABETES_PROJECT_ROOT` to the project root, or fix the import named in the reason.

What `langgraph_backend.py` does, so there are no surprises:

* Calls `agent.graph.run_agent(user_text, thread_id, is_reply)`, exactly like `agent/cli.py`.
* Imports the agent lazily, only in this mode, and appends (never prepends) the project root to `sys.path`.
* After the call it **reads** the conversation state the agent already stores in its in-memory checkpointer
  (`get_graph().get_state(...)`) and builds `tool_history`. It writes nothing and needs no backend change.
* If that read fails for any reason, the four guaranteed fields are still returned.

Prefer your own adapter? Create a class with the three members above and call
`integration.agent_interface.set_backend(MyAdapter())` once at the top of `streamlit_app.py`.

## 9. Expected backend response structure

```python
{
  # guaranteed by the current backend
  "status": "finished" | "waiting_for_user" | "error",
  "message": "text to show",
  "iterations": 3,            # int >= 0
  "limit_reached": False,     # bool

  # OPTIONAL: add when available; otherwise the monitor shows "Not available from backend"
  "tools_used": ["search_health_documents", "query_diabetes_graph"],
  "tool_history": [
    {
      "name": "search_health_documents",
      "ok": True,                                   # True | False | omit
      "input_summary": 'search "risk factors", top 4 passages',
      "output_summary": "status: ok; 4 passage(s)",
      "error": None,                                # text when ok is False
      "sources": [{"title": "03_Risk_Factors_Type_2_Diabetes.pdf", "locator": "page 2"}],
    },
  ],
}
```

Normalization rules (all covered by tests): a missing status becomes `"unknown"`; bad types become `None`;
summaries are clipped to 300 characters; entries without a tool name are dropped; if only `tool_history` is given,
`tools_used` is derived from it (never guessed from the question); `[]` means "none were called", `None` means
"the backend did not say".

## 10. Add real tool execution history later

With `GUI_BACKEND=langgraph` it already works: the adapter rebuilds the history of the request that just ran from the
agent's own messages (`AIMessage.tool_calls` paired with the `ToolMessage` result envelope).

Privacy choices made there: for `predict_diabetes_risk` only the **names** of the fields are shown, never the values;
passages are summarized as counts, not displayed.

If you later prefer the backend to supply it, return the two extra keys from `run_agent()` in the format of section 9
(for example from `values["tool_results"]` in `agent/graph.py`). The GUI needs no change.

## 11. Status: complete vs waiting for the backend

**Complete in the GUI (verified by the automated tests below)**

* All four pages, sidebar, navigation, disclaimers, responsive custom CSS.
* Chat with history, suggested questions, loading state, input validation, error notices, interrupted-request recovery.
* Thread id per conversation, New conversation reset, in-memory list of earlier conversations.
* Reply flow for `waiting_for_user`.
* Execution monitor with strict "Not available from backend" handling.
* Placeholder backend, normalization layer, ready LangGraph adapter, on-demand service status.

**Waiting for / limited by the backend**

* `tools_used` and `tool_history` are not returned by `run_agent()` itself. The adapter reconstructs them from state.
* There is no per-step timestamp, so the timeline shows order only, not times.
* **No ML input form.** The risk model is reached through the conversation: the agent asks for the values. The GUI does
  not know the model's fields, so inventing a form would be wrong. A form needs a documented backend interface (fields,
  ranges, result shape) first.
* Conversation memory lives in the agent process (`InMemorySaver`). Restarting Streamlit loses it, and "Earlier
  conversations" may point to threads the backend no longer remembers.
* The agent writes its own logs (`logs/agent_log.jsonl`) and sends text to its language-model provider. The GUI
  cannot change that; the UI warns users not to type identifying details.
* Arabic text is displayed right-to-left per paragraph; the interface language itself is English.

### What was actually tested

* `python -m pytest tests_gui -q`: **89 passed** (normalization, missing fields, error responses, empty input, session
  helpers, adapter helpers, and the real Streamlit script run through `streamlit.testing` with a scripted backend).
* The adapter was also run once against the real `agent/` code from your zip (real graph, real tool node, real message
  objects; only the LLM and final-answer nodes were replaced by stand-ins). Tool history, tool errors, and
  per-request isolation worked.
* **Not tested:** Gemini, Neo4j, ChromaDB, the ML model, and the visual look in a real browser (no browser was
  available). Open the app once and check the layout.
