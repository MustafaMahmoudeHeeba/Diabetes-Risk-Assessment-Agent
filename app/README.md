# app/ - Streamlit GUI

## Purpose
The main user interface. Streamlit calls the LangGraph agent **directly as a Python function** (`agent.graph.run_agent`). There is no REST backend.

## Expected files
- `streamlit_app.py` - entry point (`streamlit run app/streamlit_app.py`)
- `pages/` - additional Streamlit pages
- `components/` - reusable UI pieces

## Intended GUI (not implemented yet)
- Home page introducing the Diabetes Risk Assessment Assistant
- Chat interface for user questions
- Health-indicator input section for ML risk assessment
- Section for educational information retrieved from ChromaDB
- Section for knowledge graph information when applicable
- Clear presentation of the final agent response
- Visible medical disclaimer: educational only, not a diagnostic system

## Rules
Use only the interface contracts in the root `README.md`. Do not import ML/RAG/Neo4j internals directly except for display needs agreed with their owners.
