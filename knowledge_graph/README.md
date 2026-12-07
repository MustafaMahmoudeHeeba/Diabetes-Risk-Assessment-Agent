# knowledge_graph/ - Neo4j component

## Purpose
Represent and query relationships between diabetes conditions, symptoms, risk factors, screening tests and
the insulin-resistance mechanism.

## Files
- `connection.py` - single reused Neo4j driver; read-only and write sessions
- `schema.py` - labels, relationship types, uniqueness constraints, expected counts
- `populate.py` - validates and imports `neo4j/data/nodes.csv` and `relationships.csv`
- `queries.py` - exposes `query_diabetes_graph(condition, query_type)`

## Setup
1. Start Neo4j (e.g. Docker: `docker run -d -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/<password> neo4j:5`).
2. Copy `.env.example` to `.env` and set `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`.
3. From the project root: `python -m knowledge_graph.populate --reset`
   (expects 54 nodes and 68 relationships; prints `IMPORT OK`).
   `--reset` wipes the graph first. Use it whenever the CSVs change or remove an existing relationship,
   because MERGE alone never deletes old relationships.
4. Try the tool: `python -m knowledge_graph.queries "type 2 diabetes" risk_factors`

## Graph model
Labels: `Condition` (C..), `Symptom` (S..), `RiskFactor` (R..), `ScreeningTest` (T..), `Mechanism` (M..).

| Relationship | Direction | Meaning |
|---|---|---|
| HAS_SYMPTOM | Condition -> Symptom | listed symptom |
| HAS_RISK_FACTOR | Condition -> RiskFactor | stated risk factor |
| CAN_CAUSE | RiskFactor -> Condition | risk factor that can cause the condition (e.g. too much insulin -> hypoglycemia) |
| MORE_COMMON_IN | Condition -> RiskFactor | age-related association, not a direct cause |
| HAS_BIOMARKER | Condition -> RiskFactor | autoimmune marker (autoantibodies), not a conventional risk factor |
| TESTED_BY | Condition -> ScreeningTest | laboratory blood test |
| ASSESSED_BY | Condition -> ScreeningTest | risk-assessment questionnaire, NOT a laboratory test |
| CAN_LEAD_TO | Condition -> Condition | source says the first can lead to the second |
| ASSOCIATED_WITH | Condition -> Condition | co-occurrence only |
| CONTRIBUTES_TO | Mechanism -> Condition | insulin resistance plays a role in the condition |

Every relationship stores `source_document`, `source_page` (real PDF page, or the section heading for web pages),
`source_url`, `supporting_evidence` and `needs_verification`.

## Tool interface
`query_diabetes_graph(condition, query_type="overview")` where `query_type` is
`symptoms | risk_factors | screening_tests | overview`. `condition` can also be the mechanism name
(e.g. "insulin resistance"). Returns a JSON-serializable dict with `status`
(`ok | no_data | not_found | ambiguous | invalid_input | error`), `condition`, `query_type`, `count`,
`results`, `message`, optional `candidates` and `relationship_notes`. It never raises.

## Notes
Follow `neo4j/data/Neo4j_Implementation_Specification.pdf`. Put reusable Cypher in `neo4j/cypher/`.
Do **not** add `__init__.py` to the root `neo4j/` folder (it would shadow the `neo4j` driver).
Independent of Ollama.
