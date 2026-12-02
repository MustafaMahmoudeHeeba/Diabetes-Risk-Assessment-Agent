import pytest
from rag.ingestion import ingest
from rag.retrieval import retrieve_diabetes_info


@pytest.fixture(scope="module", autouse=True)
def _ingested():
    ingest()          # safe to repeat: ingestion uses upsert


def test_returns_results_with_source_metadata():
    r = retrieve_diabetes_info("What are the symptoms of diabetes?")
    assert r["status"] == "ok" and r["results"]
    for item in r["results"]:
        assert item["text"] and item["source"] and item["page"] >= 1


def test_top_k_is_respected():
    r = retrieve_diabetes_info("diabetes prevention", top_k=2)
    assert len(r["results"]) == 2


def test_symptoms_query_finds_symptoms_document():
    r = retrieve_diabetes_info("feeling very thirsty and urinating often")
    assert any("Symptoms" in x["source"] for x in r["results"])


@pytest.mark.parametrize("bad", ["", "   ", None, 123])
def test_invalid_query_returns_error_without_crashing(bad):
    r = retrieve_diabetes_info(bad)
    assert r["status"] == "error" and r["results"] == []