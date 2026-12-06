# knowledge_graph/ - Neo4j component

## Purpose
Represent and query relationships between diabetes conditions, symptoms, risk factors and screening tests.

## Files
- `connection.py` - single reused Neo4j driver; read-only and write sessions
- `schema.py` - labels, relationship types, uniqueness constraints, expected counts
- `populate.py` - validates and imports `neo4j/data/nodes.csv` and `relationships.csv` (idempotent)
- `queries.py` - exposes `query_diabetes_graph(condition, query_type)`

## Setup
1. Start Neo4j (e.g. Docker: `docker run -d -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/<password> neo4j:5`).
2. Copy `.env.example` to `.env` and set `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`.
3. From the project root: `python -m knowledge_graph.populate`
   (expects 44 nodes and 44 relationships; prints `IMPORT OK`).
4. Try the tool: `python -m knowledge_graph.queries "type 1 diabetes" symptoms`

## Tool interface
`query_diabetes_graph(condition, query_type="overview")` where `query_type` is
`symptoms | risk_factors | screening_tests | overview`. Returns a JSON-serializable dict with
`status` (`ok | no_data | not_found | ambiguous | invalid_input | error`), `condition`, `query_type`,
`count`, `results`, `message` and optional `candidates`. It never raises.

## Notes
Follow `neo4j/data/Neo4j_Implementation_Specification.pdf`. Put reusable Cypher in `neo4j/cypher/`.
Do **not** add `__init__.py` to the root `neo4j/` folder (it would shadow the `neo4j` driver).
Independent of Ollama.
