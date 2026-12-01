# agent/ - LangGraph agent

## Purpose
Orchestrates the three independent tools using a local Ollama LLM and produces the final response.

## Expected files
`graph.py` (graph + `run_agent`), `nodes.py`, `tools.py`, `state.py`, `prompts.py`

## Intended architecture
- State definition; LLM node (Ollama); tool node; conditional edges; final-response generation
- Maximum of **5** iterations per request
- Dynamic tool selection (not every tool on every request)
- Asks the user for missing information instead of guessing
- Input validation and error handling (tool errors, Ollama unavailable/model missing/timeout)
- Logs every iteration, selected tool, tool input and tool output (to `logs/`)
- Never fabricates predictions, relationships, or document references; answers only from tool results
- Educational only: no diagnosis, no treatment advice
