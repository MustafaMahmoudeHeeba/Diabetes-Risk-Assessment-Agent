# knowledge_graph/ - Neo4j component

## Purpose
Represent and query relationships between diabetes conditions, symptoms, risk factors and screening tests.

## Expected files
`connection.py`, `schema.py` (constraints/indexes), `populate.py` (imports `neo4j/data/nodes.csv` and `relationships.csv`), `queries.py` (exposes `query_diabetes_graph`)

## Notes
Follow `neo4j/data/Neo4j_Implementation_Specification.pdf`. Put reusable Cypher in `neo4j/cypher/`. Do **not** add `__init__.py` to the root `neo4j/` folder (it would shadow the `neo4j` driver). Independent of Ollama. Testable via `tests/test_neo4j/`.
