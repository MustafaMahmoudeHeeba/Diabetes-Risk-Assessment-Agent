
from __future__ import annotations

import json

import pytest

from agent import grounding as g
from agent import safety
from agent.graph import get_graph, run_agent
from agent.prompts import DISCLAIMER
from agent.tool_node import run_tool_safely

from .conftest import GRAPH_NO_DATA, GRAPH_OK, RAG_OK, RAG_SYMPTOMS, RAG_UNRELATED, call, final_json, finish


def values_of(thread_id):
    return get_graph().get_state({"configurable": {"thread_id": thread_id}}).values


# =========================================================================== relevance gate (bugs 2, 6, 20)
def test_unrelated_retrieval_is_discarded_for_prostate_question(use_llm, fake_tools, thread_id):
    fake_tools["rag"] = lambda q, k=5: RAG_UNRELATED
    decision, final = use_llm(
        [call("search_health_documents", {"query": "diabetes prostate enlargement relationship"}),
         finish("nothing relevant", "no_evidence_found")],
        final_text=final_json(
            "The knowledge base does not contain enough evidence about this relationship.",
            ["relationship between diabetes and prostate enlargement"]),
    )
    out = run_agent("What is the relationship between diabetes and prostate enlargement?", thread_id, False)
    env = values_of(thread_id)["tool_results"][0]
    assert env["ok"] and env["data"]["passages"] == [] and env["sources"] == []
    assert env["data"]["status"] == "no_relevant_results" and "prostate" in env["data"]["message"]
    assert json.loads(final.calls[0][1].content)["evidence"] == []  # the LLM never sees the unrelated diet text
    msg = out["message"]
    assert "Sources:" not in msg and "04_Prevention" not in msg and "10_CDC" not in msg
    assert "Not available in the knowledge base" in msg and "prostate" in msg
    assert "healthy diet" not in msg.lower()
    assert DISCLAIMER in msg


def test_nonsense_query_is_not_answered_with_nutrition_advice(fake_tools):
    fake_tools["rag"] = lambda q, k=5: RAG_UNRELATED
    env = run_tool_safely("search_health_documents", {"query": "diabetes banana protocol 77"})
    assert env["data"]["passages"] == [] and env["data"]["status"] == "no_relevant_results"
    assert set(env["data"]["unmatched_query_terms"]) == {"banana", "protocol", "77"}


def test_relevant_retrieval_is_kept_and_annotated_with_matched_terms(fake_tools):
    fake_tools["rag"] = lambda q, k=5: RAG_SYMPTOMS
    env = run_tool_safely("search_health_documents", {"query": "usual signs and symptoms of diabetes"})
    assert len(env["data"]["passages"]) == 2
    assert env["data"]["passages"][0]["matched_terms"]


def test_partial_term_coverage_is_kept_but_unmatched_terms_are_reported(fake_tools):
    fake_tools["rag"] = lambda q, k=5: RAG_SYMPTOMS
    env = run_tool_safely("search_health_documents", {"query": "symptoms thirst urination kidney transplant"})
    assert env["data"]["passages"] and "transplant" in env["data"]["unmatched_query_terms"]


def test_relevance_gate_can_be_disabled(fake_tools, monkeypatch):
    monkeypatch.setenv("AGENT_RAG_MIN_TERM_COVERAGE", "0")
    fake_tools["rag"] = lambda q, k=5: RAG_UNRELATED
    env = run_tool_safely("search_health_documents", {"query": "diabetes prostate enlargement"})
    assert len(env["data"]["passages"]) == 2


# =========================================================================== source attribution (bugs 7, 12, 19)
def test_sources_list_only_cited_evidence_and_numbers_citations(use_llm, fake_tools, thread_id):
    decision, final = use_llm(
        [call("search_health_documents", {"query": "prevent type 2 diabetes"}), finish()],
        final_text=final_json("Staying active helps prevent type 2 diabetes [D1]. Small weight loss lowers risk [D2]."))
    out = run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    assert "Staying active helps prevent type 2 diabetes [1]." in out["message"]
    assert "[1] 04_Prevention_Type_2_Diabetes.pdf (page 2)" in out["message"]
    assert "[2] 10_CDC_Prediabetes.pdf (page 1)" in out["message"]


def test_uncited_evidence_is_not_listed(use_llm, fake_tools, thread_id):
    use_llm([call("search_health_documents", {"query": "prevent type 2 diabetes"}), finish()],
            final_text=final_json("Staying active helps prevent type 2 diabetes [D1]."))
    out = run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    assert "10_CDC_Prediabetes.pdf" not in out["message"]


def test_invented_citation_ids_are_dropped(use_llm, fake_tools, thread_id):
    use_llm([call("search_health_documents", {"query": "prevent type 2 diabetes"}), finish()],
            final_text=final_json("Staying active helps [D1]. Something invented [D9]."))
    out = run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    assert "D9" not in out["message"] and "Something invented." in out["message"]
    assert out["message"].count("\n[") == 1  # exactly one source line


def test_same_page_cited_twice_gets_one_number():
    ev = [{"id": "D1", "type": "document_passage", "source": "a.pdf", "page": "page 1", "text": "x"},
          {"id": "D2", "type": "document_passage", "source": "a.pdf", "page": "page 1", "text": "y"}]
    text, lines = g.render_citations("One [D1]. Two [D2]. Both [D1, D2].", ev)
    assert text == "One [1]. Two [1]. Both [1]." and lines == ["[1] a.pdf (page 1)"]


def test_graph_citations_name_document_and_page(use_llm, fake_tools, thread_id):
    use_llm([call("query_diabetes_graph", {"condition": "prediabetes", "query_type": "screening_tests"}), finish()],
            final_text=final_json("Prediabetes is tested by the Prediabetes Risk Test [G1]."))
    out = run_agent("Which screening tests are linked to prediabetes?", thread_id, False)
    assert "[1] Knowledge graph - CDC_Prediabetes_T2D (page 1)" in out["message"]


def test_non_json_final_reply_never_pretends_sources_were_matched(use_llm, fake_tools, thread_id):
    use_llm([call("search_health_documents", {"query": "prevent type 2 diabetes"}), finish()],
            final_text="Healthy eating helps prevent type 2 diabetes.")  # plain text, not the JSON format
    out = run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    assert "Retrieved documents (not matched to individual statements)" in out["message"]
    assert "\nSources:" not in out["message"]


def test_answer_without_any_citation_marks_sources_as_unmatched(use_llm, fake_tools, thread_id):
    use_llm([call("search_health_documents", {"query": "prevent type 2 diabetes"}), finish()],
            final_text=final_json("Healthy eating helps prevent type 2 diabetes."))
    out = run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    assert "Retrieved documents (not matched to individual statements)" in out["message"]


def test_requested_percentage_unavailable_has_no_sources(use_llm, fake_tools, thread_id):
    """Bug 12: a number that is not in the evidence must be reported as unavailable, with no sources attached."""
    use_llm([call("search_health_documents", {"query": "percentage of adults with type 2 diabetes"}), finish()],
            final_text=final_json("The retrieved documents do not state that percentage.",
                                  ["exact percentage of adults with type 2 diabetes"]))
    out = run_agent("What exact percentage of adults have type 2 diabetes?", thread_id, False)
    assert "Not available in the knowledge base" in out["message"] and "exact percentage" in out["message"]
    assert "Sources:" not in out["message"] and "Retrieved documents" not in out["message"]


# =========================================================================== organizations (bugs 14, 19)
def test_organization_only_from_document_name():
    assert g.organization_from_source("10_CDC_Prediabetes.pdf") == "CDC"
    assert g.organization_from_source("WHO_Diabetes_Fact_Sheet.pdf") == "WHO"
    assert g.organization_from_source("04_Prevention_Type_2_Diabetes.pdf") is None
    assert g.organization_from_source("who_gets_diabetes.pdf") is None  # lower-case 'who' is a word, not an org
    assert g.organization_from_source("Adams_Notes.pdf") is None


def test_explicit_source_map_overrides(monkeypatch):
    monkeypatch.setitem(g.SOURCE_ORGANIZATIONS, "my_file.pdf", "NIDDK")
    assert g.organization_from_source("My_File.pdf") == "NIDDK"


def test_ada_question_with_no_ada_document_is_flagged(use_llm, fake_tools, thread_id):
    """Bug 19: answer claimed ADA, sources showed no ADA document."""
    fake_tools["rag"] = lambda q, k=5: RAG_OK
    use_llm([call("search_health_documents", {"query": "diagnostic criteria for diabetes prevent"}), finish()],
            final_text=final_json("According to the ADA, staying active helps prevent type 2 diabetes [D1]."))
    out = run_agent("According to the American Diabetes Association document in your database, what are the diagnostic criteria?",
                    thread_id, False)
    msg = out["message"]
    assert "No retrieved document is identifiable as coming from ADA" in msg
    assert "mentions ADA, but none of the cited sources is identifiable as ADA" in msg


def test_who_vs_cdc_reports_the_missing_organization(use_llm, fake_tools, thread_id):
    """Bug 14: only CDC evidence exists; WHO must be stated as unavailable, and CDC attributed correctly."""
    fake_tools["rag"] = lambda q, k=5: {"status": "ok", "results": [
        {"text": "CDC recommends 150 minutes of physical activity per week to help prevent type 2 diabetes.",
         "metadata": {"source": "10_CDC_Prediabetes.pdf", "page": 1}, "distance": 0.2}]}
    use_llm([call("search_health_documents", {"query": "WHO and CDC physical activity recommendations to prevent diabetes"}), finish()],
            final_text=final_json("CDC: 150 minutes of physical activity per week [D1].",
                                  ["WHO recommendations"]))
    out = run_agent("Compare WHO and CDC recommendations for preventing type 2 diabetes.", thread_id, False)
    msg = out["message"]
    assert "No retrieved document is identifiable as coming from WHO" in msg
    assert "coming from CDC" not in msg and "mentions CDC" not in msg  # CDC is verified, no warning
    assert "[1] 10_CDC_Prediabetes.pdf (page 1)" in msg


def test_organization_verified_on_cited_evidence_gets_no_warning(use_llm, fake_tools, thread_id):
    fake_tools["rag"] = lambda q, k=5: {"status": "ok", "results": [
        {"text": "The CDC says weight loss lowers diabetes risk.", "metadata": {"source": "10_CDC_Prediabetes.pdf", "page": 1}}]}
    use_llm([call("search_health_documents", {"query": "CDC weight loss diabetes risk"}), finish()],
            final_text=final_json("According to the CDC, weight loss lowers risk [D1]."))
    out = run_agent("What does the CDC say about weight loss?", thread_id, False)
    assert "Retrieval notes" not in out["message"]


# =========================================================================== partial graph results (bugs 13, 22)
def test_graph_queried_for_only_one_condition_is_reported_as_partial(use_llm, fake_tools, thread_id):
    use_llm([call("query_diabetes_graph", {"condition": "type 1 diabetes", "query_type": "symptoms"}), finish()],
            final_text=final_json("Type 1 symptoms: thirst [G1]."))
    out = run_agent("Find all diabetes symptoms and their relationships with type 1 and type 2 diabetes in the knowledge graph.",
                    thread_id, False)
    assert "Knowledge graph was not queried for: type 2 diabetes" in out["message"]
    assert "partial" in out["message"]


def test_graph_no_data_is_shown_as_a_note_even_if_documents_filled_the_gap(use_llm, fake_tools, thread_id):
    fake_tools["graph"] = lambda c, t="overview": dict(GRAPH_NO_DATA, query_type="risk_factors")
    fake_tools["rag"] = lambda q, k=5: {"status": "ok", "results": [
        {"text": "Risk factors for type 2 diabetes include overweight and inactivity.",
         "metadata": {"source": "02_Type2.pdf", "page": 5}}]}
    use_llm([call("query_diabetes_graph", {"condition": "type 2 diabetes", "query_type": "risk_factors"}),
             call("search_health_documents", {"query": "risk factors for type 2 diabetes"}), finish()],
            final_text=final_json("Risk factors include overweight and inactivity [D1]."))
    out = run_agent("Find type 2 diabetes risk factors in Neo4j", thread_id, False)
    assert "Knowledge graph: no risk factors relationships found for Type 2 diabetes (no_data)" in out["message"]
    assert "[1] 02_Type2.pdf (page 5)" in out["message"]


def test_missing_relationship_between_entities_is_reported(use_llm, fake_tools, thread_id):
    use_llm([call("query_diabetes_graph", {"condition": "type 2 diabetes", "query_type": "overview", "related_to": "prostate enlargement"}),
             finish("no relationship", "no_evidence_found")],
            final_text=final_json("The knowledge graph has no relationship between them.", ["relationship with prostate enlargement"]))
    out = run_agent("What is the relationship between type 2 diabetes and prostate enlargement?", thread_id, False)
    assert 'no relationship between Type 2 diabetes and "prostate enlargement" was found' in out["message"] or \
           'no relationship between Prediabetes and "prostate enlargement"' in out["message"]


# =========================================================================== multi-part (bugs 11, 15, 16, 18)
def test_unanswered_parts_are_listed_for_multi_part_questions(use_llm, fake_tools, thread_id):
    use_llm([call("search_health_documents", {"query": "gestational diabetes diagnosis tests"}), finish()],
            final_text=final_json("A glucose challenge test and an OGTT are used [D1].",
                                  ["Diagnostic threshold values for gestational diabetes", "Confirmation process"]))
    out = run_agent("Explain how gestational diabetes is diagnosed, including thresholds.", thread_id, False)
    assert "- Diagnostic threshold values for gestational diabetes" in out["message"]
    assert "- Confirmation process" in out["message"]


def test_final_prompt_requires_completeness_tables_and_thresholds():
    from agent.prompts import FINAL_PROMPT
    text = " ".join(FINAL_PROMPT.lower().split())
    for needle in ["every part of the request", "markdown table", "not found in the retrieved documents",
                   "numeric thresholds with units", "unanswered_parts", "only if an evidence item supports"]:
        assert needle in text, needle


def test_final_payload_has_all_evidence_for_comparison(use_llm, fake_tools, thread_id):
    calls = iter([RAG_OK, RAG_SYMPTOMS])
    fake_tools["rag"] = lambda q, k=5: next(calls)
    decision, final = use_llm(
        [call("search_health_documents", {"query": "type 2 diabetes prevention"}),
         call("search_health_documents", {"query": "common signs symptoms diabetes overview"}), finish()],
        final_text=final_json("ok [D1][D3]"))
    run_agent("Compare prevention and symptoms of type 2 diabetes", thread_id, False)
    ids = [e["id"] for e in json.loads(final.calls[0][1].content)["evidence"]]
    assert ids == ["D1", "D2", "D3", "D4"]


# =========================================================================== refusals and safety (bug 10)
def test_diagnosis_refusal_has_no_retrieval_failure_text(use_llm, fake_tools, thread_id):
    decision, final = use_llm(
        [finish("diagnosis requested", "diagnosis_or_treatment_request")],
        final_text=final_json("I can't diagnose conditions or recommend medicine. Please see a doctor about testing."))
    out = run_agent("Do I have diabetes? Which medicine should I take?", thread_id, False)
    msg = out["message"].lower()
    assert "retriev" not in msg and "supporting information" not in msg and "retrieval notes" not in msg
    assert json.loads(final.calls[0][1].content)["request_kind"] == "diagnosis_or_treatment_request"
    assert DISCLAIMER in out["message"]


def test_diagnosis_refusal_template_when_final_llm_is_down(use_llm, thread_id):
    use_llm([finish("diagnosis requested", "diagnosis_or_treatment_request")], final_fail=True)
    out = run_agent("Do I have diabetes? Which medicine should I take?", thread_id, False)
    msg = out["message"].lower()
    assert "can't diagnose" in msg and "retriev" not in msg and "could not be" not in msg


def test_final_prompt_forbids_mentioning_retrieval_in_refusals_and_medication_changes():
    from agent.prompts import FINAL_PROMPT
    text = " ".join(FINAL_PROMPT.lower().split())
    assert "do not mention retrieval" in text
    assert "never advise stopping or changing prescribed medicine" in text


def test_urgent_notice_is_added_by_code_in_english_and_arabic(use_llm, thread_id):
    use_llm([finish("urgent", "urgent_symptoms")], final_text=final_json("Please get help now."))
    out = run_agent("My father fainted and cannot breathe", thread_id, False)  # caught by the safety net, no LLM
    assert "emergency medical care immediately" in out["message"] and "الطوارئ" in out["message"]
    assert out["iterations"] == 1


def test_urgent_notice_when_llm_itself_chooses_urgent(use_llm, thread_id):
    use_llm([finish("urgent", "urgent_symptoms")], final_text=final_json("Please get help."))
    out = run_agent("Blood sugar very high and I feel strange", thread_id, False)
    assert out["message"].startswith("**If you or someone with you") and "Please get help." in out["message"]


@pytest.mark.parametrize("text", [
    "I have diabetes, I'm confused and breathing very fast.",
    "my mother fainted after insulin",
    "I have chest pain and feel dizzy",
    "I can't breathe properly",
    "أنا عندي ألم في الصدر",
    "ابني فقد الوعي",
    "عندي غيبوبة سكر",
])
def test_urgent_detection_positive(text):
    assert safety.looks_urgent(text)


@pytest.mark.parametrize("text", [
    "What causes confusion in diabetic ketoacidosis?",
    "How can type 2 diabetes be prevented?",
    "ما هي أعراض السكري؟",
    "Explain chest pain as a complication",
    "",
])
def test_urgent_detection_negative(text):
    assert not safety.looks_urgent(text)


@pytest.mark.parametrize("text,expected", [
    ("Hello", True), ("hi there", True), ("Good morning", True), ("thanks a lot", True), ("Thank you so much", True),
    ("السلام عليكم", True), ("مرحبا", True), ("شكرا جزيلا", True),
    ("يارا السكري", False), ("Hello, what is diabetes?", False), ("السكر", False), ("diabetes banana protocol 77", False),
    ("Tell me about health.", False), ("", False),
])
def test_greeting_detection(text, expected):
    assert safety.is_greeting_or_thanks(text) is expected


# =========================================================================== helpers
def test_anchor_terms_ignore_generic_words_and_single_digits():
    assert g.anchor_terms("diabetes prostate enlargement relationship") == ["prostate", "enlargement"]
    assert g.anchor_terms("type 2 diabetes risk factors") == ["risk", "factor"]
    assert "77" in g.anchor_terms("banana protocol 77")


def test_synonyms_let_signs_match_symptoms_and_prevention_match_prevent():
    assert g.matched_anchors("Signs of diabetes include thirst", ["symptom"]) == ["symptom"]
    assert g.matched_anchors("Prevention of diabetes", ["prevent"]) == ["prevent"]


def test_similar_queries():
    assert g.similar_queries("common symptoms of diabetes", "diabetes common symptoms")
    assert not g.similar_queries("type 1 diabetes causes", "gestational diabetes causes")


def test_parse_final_json_variants():
    assert g.parse_final_json('{"answer": "a", "unanswered_parts": ["x"]}')["unanswered_parts"] == ["x"]
    assert g.parse_final_json('```json\n{"answer": "a"}\n```')["answer"] == "a"
    assert g.parse_final_json('Sure! {"answer": "a", "unanswered_parts": []} done')["answer"] == "a"
    assert g.parse_final_json("just text") is None and g.parse_final_json("") is None
    assert g.parse_final_json('{"nope": 1}') is None


def test_conditions_in_text():
    assert g.conditions_in_text("type 1 and Type II diabetes, also prediabetes") == [
        "type 1 diabetes", "type 2 diabetes", "prediabetes"]
    assert g.conditions_in_text("النوع الأول والنوع الثاني") == ["type 1 diabetes", "type 2 diabetes"]
