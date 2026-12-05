from conftest import FakeModel, call, say

from plant_insights.assistant import OUT_OF_SCOPE, PlantAssistant
from plant_insights.llm import LLMError


def build(config, daily, *replies):
    model = FakeModel(*replies)
    return PlantAssistant(daily, config, model), model


def test_tool_call_then_verified_answer(config, small_daily):
    assistant, model = build(
        config,
        small_daily,
        call("top_n_plants", metric="downtime_pct", order="worst", n=1, period="2025-01"),
        say("Plant Bravo had the most downtime, at 50.0%."),
    )
    answer = assistant.ask("Who had the most downtime in January?")
    assert (answer.source, answer.rejected) == ("model", [])
    assert answer.tool_calls[0].result["results"][0]["value"] == 50.0
    tool_message = model.requests[1][0][-1]
    assert (tool_message["role"], tool_message["tool_name"]) == ("tool", "top_n_plants")


def test_invented_number_is_retried(config, small_daily):
    assistant, model = build(
        config,
        small_daily,
        call("get_plant_detail", plant="bravo", period="2025-01"),
        say("Bravo missed target by 123 units."),
        say("Plant Bravo reached 50.0% of target."),
    )
    answer = assistant.ask("How was Bravo in January?")
    assert answer.source == "model"
    assert answer.rejected == [["123"]]
    assert "123" in model.requests[-1][0][-1]["content"]


def test_repeated_invention_falls_back_to_code(config, small_daily):
    assistant, _ = build(
        config,
        small_daily,
        call("get_plant_detail", plant="bravo", period="2025-01"),
        say("About 777 units short."),
        say("Roughly 888 units short."),
    )
    answer = assistant.ask("How was Bravo in January?")
    assert answer.source == "fallback"
    assert "777" not in answer.text and "888" not in answer.text
    assert "attainment 50.0%" in answer.text


def test_answer_without_a_tool_is_never_shown(config, small_daily):
    assistant, _ = build(config, small_daily, say("It is 99%."), say("Definitely 99%."))
    answer = assistant.ask("What is the attainment?")
    assert (answer.text, answer.source) == (OUT_OF_SCOPE, "none")
    assert assistant.history == []


def test_model_can_correct_a_bad_tool_call(config, small_daily):
    assistant, _ = build(
        config,
        small_daily,
        call("get_plant_detail", plant="Zulu"),
        call("get_plant_detail", plant="Plant Alpha"),
        say("Plant Alpha ranks 1."),
    )
    answer = assistant.ask("How is Zulu... I mean Alpha?")
    assert answer.source == "model"
    assert "error" in answer.tool_calls[0].result


def test_only_errors_returns_the_error_without_model_prose(config, small_daily):
    assistant, _ = build(
        config, small_daily, call("get_plant_detail", plant="Zulu"), say("Zulu is great.")
    )
    answer = assistant.ask("How is Zulu?")
    assert answer.source == "none"
    assert answer.text.startswith("Unknown plant")


def test_tool_loop_is_bounded(config, small_daily):
    repeat = [call("get_plant_detail", plant="alpha")] * config.assistant.max_tool_rounds
    assistant, model = build(config, small_daily, *repeat, say("Plant Alpha ranks 1."))
    assert assistant.ask("Alpha?").source == "model"
    assert model.requests[-1][1] is None  # final request offers no tools


def test_history_is_sent_with_the_next_question(config, small_daily):
    assistant, model = build(
        config,
        small_daily,
        call("get_plant_detail", plant="alpha"),
        say("Plant Alpha ranks 1."),
        call("get_trend", plant="alpha", metric="downtime_pct"),
        say("It improved."),
    )
    assistant.ask("How is Alpha?")
    assistant.ask("And its downtime?")
    contents = [m["content"] for m in model.requests[2][0] if isinstance(m, dict)]
    assert "How is Alpha?" in contents


def test_model_down_during_question(config, small_daily):
    assistant, _ = build(config, small_daily, LLMError("Ollama is not running"))
    answer = assistant.ask("Alpha?")
    assert (answer.source, answer.text) == ("none", "Ollama is not running")


def test_model_down_after_tool_still_gives_data(config, small_daily):
    assistant, _ = build(
        config, small_daily, call("get_plant_detail", plant="alpha"), LLMError("timeout")
    )
    answer = assistant.ask("Alpha?")
    assert answer.source == "fallback"
    assert "Plant Alpha ranks 1" in answer.text


def test_summary_verified(config, synthetic):
    assistant, model = build(config, synthetic, say("Five plants were reviewed."))
    assert assistant.summarize().source == "model"
    assert '"plants_ranked_by_score"' in model.requests[0][0][1]["content"]


def test_summary_falls_back(config, synthetic):
    assistant, _ = build(config, synthetic, say("Output rose 4242%."), say("It rose 4343%."))
    answer = assistant.summarize()
    assert answer.source == "fallback"
    assert answer.rejected == [["4242"], ["4343"]]
    assert "Best by composite score" in answer.text


def test_summary_when_model_is_down(config, synthetic):
    assistant, _ = build(config, synthetic, LLMError("down"))
    answer = assistant.summarize()
    assert (answer.source, answer.note) == ("fallback", "down")
