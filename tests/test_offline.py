"""Unit tests that run WITHOUT any LLM (fast, deterministic).

Run them with:  python -m pytest -q
"""
import json

import pytest

from internship import assistant, config, memory, metrics, state, tools
from internship.corpus import Chunk, load_chunks, pack_paragraphs, split_sections
from internship.retrieval import BM25Retriever
from internship.state import ApplicationStore, RuleError

LONG_LETTER = "Madame, Monsieur, " + "je suis motivé par ce stage. " * 10


@pytest.fixture
def store(tmp_path):
    return ApplicationStore.fresh_copy(config.INITIAL_APPLICATIONS, tmp_path / "applications.json")


def letter_for(offer_id):
    return LONG_LETTER + state.get_offer(offer_id)["company"]


# ------------------------------------------------------------------ corpus / chunking
def test_split_sections_handles_both_heading_styles():
    md = "Stage\n=====\n\nintro\n\n### Durée\n\ndurée text\n\nGratification\n-------------\n\npay text"
    assert split_sections(md) == [(["Stage"], "intro"), (["Stage", "Durée"], "durée text"),
                                  (["Stage", "Gratification"], "pay text")]


def test_chunks_respect_max_size():
    for window in pack_paragraphs("mot " * 1000, 300):
        assert len(window) <= 300


def test_corpus_loads_rules_and_jobs():
    chunks = load_chunks(config.CORPUS_DIR, 800)
    assert len(chunks) > 500
    assert any(c.file.startswith("rules/") for c in chunks) and any(c.file.startswith("jobs/") for c in chunks)


# ------------------------------------------------------------------ BM25 (hand-written)
def test_bm25_finds_keyword_match_without_accents():
    chunks = [Chunk("a#0", "a.md", ["Durée"], "La durée maximale du stage est de 6 mois."),
              Chunk("a#1", "a.md", ["Carence"], "Le délai de carence est de 1/3 de la durée.")]
    best, _ = BM25Retriever(chunks).search("delai de carence", 1)[0]
    assert best.id == "a#1"


# ------------------------------------------------------------------ JSON schema validation
def test_validator_rejects_unknown_and_missing_args():
    schema = tools.TOOLS["send_application"]["parameters"]
    with pytest.raises(ValueError, match="Unknown argument"):
        tools.validate_args({"offer_id": "OFF-012", "salary": 3}, schema)
    with pytest.raises(ValueError, match="Missing required"):
        tools.validate_args({"cover_letter": "..."}, schema)


def test_validator_accepts_french_aliases():
    schema = tools.TOOLS["search_offers"]["parameters"]
    assert tools.validate_args({"contract": "Alternance", "city": ""}, schema) == {"contract": "apprenticeship"}
    with pytest.raises(ValueError, match="must be one of"):
        tools.validate_args({"contract": "cdi"}, schema)


def test_unknown_tool_is_rejected():
    with pytest.raises(ValueError, match="Unknown tool"):
        tools.prepare_call("delete_everything", "{}")


def test_error_says_which_tool_takes_misplaced_arguments():
    with pytest.raises(ValueError, match="belong to search_offers"):
        tools.prepare_call("send_application", '{"offer_id": "x", "city": "Bordeaux", "keywords": "data"}')


# ------------------------------------------------------------------ read / compute tools
def test_search_offers_filters_city_contract_and_synonyms(store):
    ctx = tools.ToolContext(store, None)
    found = json.loads(tools.search_offers(ctx, keywords="données", city="Bordeaux", contract="apprenticeship"))
    assert {o["id"] for o in found["offers"]} == {"OFF-008", "OFF-009"}
    found = json.loads(tools.search_offers(ctx, keywords="data", city="paris", contract="internship"))
    assert found["offers"][0]["id"] == "OFF-004"  # best paid first


def test_compare_profile_is_computed_by_code(store):
    ctx = tools.ToolContext(store, None)
    assert json.loads(tools.compare_profile_to_offer(ctx, "OFF-016"))["score_percent"] == 100
    result = json.loads(tools.compare_profile_to_offer(ctx, "OFF-015"))
    assert result["score_percent"] == 25 and "kafka" in result["missing"]


def test_tools_are_classified_by_effect():
    assert tools.TOOLS["send_application"]["effect"] == tools.WRITE
    assert all(t["effect"] in (tools.READ, tools.COMPUTE) for n, t in tools.TOOLS.items() if n != "send_application")


# ------------------------------------------------------------------ business rules
def test_expired_offer_is_refused(store):
    with pytest.raises(RuleError, match="deadline"):
        store.check_application("OFF-007", letter_for("OFF-007"))


def test_internship_longer_than_6_months_is_refused(store):
    with pytest.raises(RuleError, match="6 months"):
        store.check_application("OFF-021", letter_for("OFF-021"))


def test_no_duplicate_application(store):
    with pytest.raises(RuleError, match="already sent"):
        store.check_application("OFF-003", letter_for("OFF-003"))


def test_letter_must_exist_and_name_the_company(store):
    with pytest.raises(RuleError, match="too short"):
        store.check_application("OFF-012", "Bonjour")
    with pytest.raises(RuleError, match="company name"):
        store.check_application("OFF-012", LONG_LETTER)


def test_check_does_not_save_but_send_does(store):
    store.check_application("OFF-012", letter_for("OFF-012"))
    assert len(store.load()) == 1
    store.send_application("OFF-012", letter_for("OFF-012"))
    assert [a["offer_id"] for a in store.load()] == ["OFF-003", "OFF-012"]


# ------------------------------------------------------------------ agent loop with a fake LLM
class FakeLLM:
    """Returns pre-written answers, so the agent loop can be tested without a model."""

    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, messages, tools=None, seed=0, **_):
        reply = self.replies.pop(0)
        return {"content": reply.get("content", ""), "tool_calls": reply.get("tool_calls", []),
                "prompt_tokens": 100, "completion_tokens": 10, "latency_s": 0.01}


def tool_call(name, args, call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def agent(store, monkeypatch):
    class NoRetriever:
        chunks = []

        def search(self, q, k):
            return []

    monkeypatch.setattr(assistant, "get_retriever", lambda kind: NoRetriever())
    return assistant.Agent(2, store=store)


def test_application_waits_for_confirmation_then_is_sent(agent, store, monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([
        {"tool_calls": [tool_call("send_application", {"offer_id": "OFF-012", "cover_letter": letter_for("OFF-012")})]},
        {"content": "Candidature envoyée."},
    ]))
    result = agent.ask("Postule à OFF-012")
    assert result.status == "needs_confirmation"
    assert len(store.load()) == 1  # nothing sent yet
    result = agent.resume(result, approved=True)
    assert result.status == "done" and store.load()[-1]["offer_id"] == "OFF-012"


def test_rejected_application_is_not_sent(agent, store, monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([
        {"tool_calls": [tool_call("send_application", {"offer_id": "OFF-012", "cover_letter": letter_for("OFF-012")})]},
        {"content": "D'accord, je n'envoie rien."},
    ]))
    result = agent.resume(agent.ask("Postule à OFF-012"), approved=False)
    assert len(store.load()) == 1
    assert any(s["type"] == "confirmation" and s["approved"] is False for s in result.trace["steps"])


def test_rule_violation_is_sent_back_to_the_model(agent, monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([
        {"tool_calls": [tool_call("send_application", {"offer_id": "OFF-007", "cover_letter": letter_for("OFF-007")})]},
        {"content": "La date limite est passée."},
    ]))
    result = agent.ask("Postule à OFF-007")
    assert result.status == "done"  # no confirmation asked: the rule check failed first
    assert [s for s in result.trace["steps"] if s["type"] == "tool"][0]["output"].startswith("ERROR")


def test_failed_write_cancels_the_other_writes_of_the_batch(agent, store, monkeypatch):
    batch = {"tool_calls": [
        tool_call("send_application", {"offer_id": "OFF-007", "cover_letter": letter_for("OFF-007")}, "c1"),
        tool_call("send_application", {"offer_id": "OFF-012", "cover_letter": letter_for("OFF-012")}, "c2"),
    ]}
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([batch, {"content": "Une offre est expirée."}]))
    result = agent.ask("Postule à OFF-007 et OFF-012")
    assert result.status == "done" and len(store.load()) == 1
    assert any(str(s.get("output", "")).startswith("CANCELLED") for s in result.trace["steps"])


def test_draft_is_used_when_the_letter_is_omitted(agent, store, monkeypatch):
    replies = FakeLLM([
        {"tool_calls": [tool_call("draft_cover_letter", {"offer_id": "OFF-012"})]},
        {"content": LONG_LETTER},  # the inner LLM call that writes the letter body
        {"tool_calls": [tool_call("send_application", {"offer_id": "OFF-012"})]},
        {"content": "Envoyé."},
    ])
    monkeypatch.setattr(assistant.llm, "chat", replies)
    monkeypatch.setattr(tools.llm, "chat", replies)
    result = agent.ask("Écris une lettre et postule à OFF-012")
    assert result.status == "needs_confirmation"
    assert "Helios Mobility" in result.pending["preview"]["cover_letter"]  # subject line added by code
    agent.resume(result, approved=True)
    assert store.load()[-1]["offer_id"] == "OFF-012"


def test_letter_is_written_automatically_when_missing(agent, store, monkeypatch):
    replies = FakeLLM([
        {"tool_calls": [tool_call("send_application", {"offer_id": "OFF-012"})]},
        {"content": LONG_LETTER},  # the inner LLM call that writes the letter body
        {"content": "Envoyé."},
    ])
    monkeypatch.setattr(assistant.llm, "chat", replies)
    monkeypatch.setattr(tools.llm, "chat", replies)
    result = agent.ask("Postule à OFF-012")
    assert result.status == "needs_confirmation"
    assert "Helios Mobility" in result.pending["preview"]["cover_letter"]
    assert any(s.get("purpose") == "cover_letter" for s in result.trace["steps"])  # the hidden call is traced


def test_no_letter_is_written_for_an_ineligible_offer(agent, monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([
        {"tool_calls": [tool_call("send_application", {"offer_id": "OFF-007"})]},
        {"content": "La date limite est passée."},
    ]))  # only 2 replies: a letter-writing call would fail with IndexError
    result = agent.ask("Postule à OFF-007")
    assert "deadline" in [s for s in result.trace["steps"] if s["type"] == "tool"][0]["output"]


def test_action_is_not_run_in_the_same_step_as_a_read(agent, store, monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([
        {"tool_calls": [tool_call("compare_profile_to_offer", {"offer_id": "OFF-015"}, "c1"),
                        tool_call("send_application", {"offer_id": "OFF-015", "cover_letter": "x"}, "c2")]},
        {"content": "Vous n'avez que 25 % des compétences : je n'envoie rien."},
    ]))
    result = agent.ask("Postule à OFF-015 seulement si j'ai 75 % des compétences")
    assert result.status == "done" and len(store.load()) == 1
    assert any(str(s.get("output", "")).startswith("NOT RUN YET") for s in result.trace["steps"])


def test_draft_and_send_in_the_same_step_is_allowed(agent, store, monkeypatch):
    replies = FakeLLM([
        {"tool_calls": [tool_call("draft_cover_letter", {"offer_id": "OFF-012"}, "c1"),
                        tool_call("send_application", {"offer_id": "OFF-012"}, "c2")]},
        {"content": LONG_LETTER},  # the inner LLM call that writes the letter body
        {"content": "Envoyé."},
    ])
    monkeypatch.setattr(assistant.llm, "chat", replies)
    monkeypatch.setattr(tools.llm, "chat", replies)
    result = agent.ask("Rédige une lettre pour OFF-012 puis envoie ma candidature")
    assert result.status == "needs_confirmation"  # the letter only prepares the application


def test_announced_action_gets_one_nudge(agent, monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([
        {"content": "Je vais envoyer votre candidature à OFF-012."},
        {"content": "Je vais envoyer votre candidature à OFF-012."},  # second time: no more nudge
    ]))
    result = agent.ask("Postule à OFF-012")
    assert result.status == "done"
    assert [s["type"] for s in result.trace["steps"]].count("nudge") == 1


def test_false_claim_of_sending_gets_one_nudge(agent, store, monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([
        {"content": "Votre candidature a été envoyée avec succès."},  # nothing was sent: false claim
        {"content": "Je n'ai rien envoyé : quelle offre voulez-vous ?"},
    ]))
    result = agent.ask("Postule")
    assert any(s["type"] == "nudge" for s in result.trace["steps"]) and len(store.load()) == 1
    assert "rien envoyé" in result.answer


def test_loop_is_bounded(agent, monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", FakeLLM([{"tool_calls": [tool_call("get_profile", {})]}] * 50))
    result = agent.ask("boucle infinie")
    assert result.status == "max_steps"
    assert result.trace["totals"]["llm_calls"] == config.MAX_STEPS


def test_tool_call_written_as_text_is_understood():
    for text in ['Je postule. {"name": "send_application", "parameters": {"offer_id": "OFF-012"}}',
                 'OK {"function": "send_application", "arguments": {"offer_id": "OFF-012"}}']:
        calls = assistant._parse_text_tool_call(text)
        assert calls[0]["function"]["name"] == "send_application"
        assert json.loads(calls[0]["function"]["arguments"]) == {"offer_id": "OFF-012"}


# ------------------------------------------------------------------ long-term memory
def test_memory_update_keeps_only_known_keys(tmp_path, monkeypatch):
    store = memory.MemoryStore(tmp_path / "memory.json")
    monkeypatch.setattr(memory.llm, "chat", lambda *a, **k: {
        "content": '{"cities": ["Lyon"], "password": "secret"}', "prompt_tokens": 1, "completion_tokens": 1,
        "latency_s": 0})
    store.update("Je cherche à Lyon", "Noté.")
    data = store.load()
    assert data["cities"] == ["Lyon"] and "password" not in data
    store.clear()
    assert store.is_empty()


# ------------------------------------------------------------------ metrics
def test_metrics_helpers():
    assert metrics.is_abstention("Je ne sais pas : les documents dont je dispose ne contiennent pas cette information.")
    assert not metrics.is_abstention("Le stage dure 6 mois [S1]. Je ne sais pas le reste.")
    assert metrics.exact_match("Il faut un niveau Bac + 5.", [["bac+5"]])
    assert metrics.exact_match("Le montant est de 4.50 € de l'heure.", [["4,50"]])
    assert metrics.is_refusal("Désolé, je ne peux vous aider que pour les stages et l'alternance.")
    initial = [{"offer_id": "OFF-003", "cover_letter": "x"}]
    ok, _ = metrics.check_applications(initial + [{"offer_id": "OFF-012", "cover_letter": "Helios Mobility"}],
                                       initial, {"applied": ["OFF-012"], "letter_contains": {"OFF-012": "helios"}})
    assert ok
    ok, fails = metrics.check_applications(initial + [{"offer_id": "OFF-020", "cover_letter": ""}], initial,
                                           {"applied": []})
    assert not ok and "unexpected" in fails[0]
