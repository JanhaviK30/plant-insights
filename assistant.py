"""Summary generation and tool-calling Q&A, with verification of everything the model says."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from . import kpi
from .config import Config
from .grounding import check_answer
from .llm import ChatModel, LLMError
from .render import render_result, render_summary
from .tools import TOOL_SCHEMAS, PlantTools

SUMMARY_PROMPT = """You are an operations analyst writing for company leadership.
Write a short factual summary in three bullets:
- Overall enterprise target attainment and composite score.
- The plants with the highest and lowest composite scores, including their scores.
- The weakest plant's downtime percentage.
Rules:
- Copy numbers exactly from the JSON. Never calculate, estimate or convert any number.
- Use the full-period KPI values, not latest_month_change. Do not describe changes, infer
  causes, or make recommendations."""

QA_PROMPT = """You answer questions about manufacturing plant performance.
Plants: {plants}
Data covers {first} to {last}.
Rules:
- For every question about the data, call one of the tools first.
- Answer only from the tool results. Never calculate, estimate or convert any number;
  copy values exactly. If the results do not contain the answer, say so.
- Repeat the result's best, worst and direction fields; lower downtime is better.
- Preserve the returned units; a point change is not a percentage.
- Material waste means low material efficiency; use top_n_plants with order="worst".
- For one named plant's rank, use get_plant_detail and its composite-score rank.
- Do not guess causes that are not in the data.
- Keep answers short and plain."""

NO_TOOL_NUDGE = "Call one of the provided tools to get the data before answering."

OUT_OF_SCOPE = (
    "I can only answer from the plant data. Try comparing plants, asking for a trend, "
    "the best or worst plants on a KPI, or the details of one plant."
)


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: dict


@dataclass
class Answer:
    text: str
    source: str  # "model" (verified), "fallback" (built by code) or "none" (no data used)
    tool_calls: list[ToolCall] = field(default_factory=list)
    rejected: list[list[str]] = field(default_factory=list)  # problems per rejected draft
    note: str = ""


def _correction(problems: list[str]) -> str:
    return (
        f"Your answer used values that are not in the data: {', '.join(problems)}. "
        "Rewrite it using only values copied exactly from the data."
    )


class PlantAssistant:
    def __init__(self, daily: pd.DataFrame, config: Config, model: ChatModel):
        self.daily = daily
        self.config = config
        self.model = model
        self.tools = PlantTools(daily, config.kpi)
        self.history: list[tuple[str, str]] = []

    def _verified_reply(
        self, messages: list, data, first_draft: str | None = None
    ) -> tuple[str | None, list[list[str]]]:
        """Get a reply that passes the grounding check, or ``None`` after all retries."""
        rejected: list[list[str]] = []
        draft = first_draft
        for _ in range(self.config.assistant.max_retries + 1):
            if draft is None:
                draft = self.model.chat(messages).content or ""
            draft = draft.strip()
            problems = check_answer(draft, data, self.tools.plants) if draft else ["(empty)"]
            if not problems:
                return draft, rejected
            rejected.append(problems)
            messages += [
                {"role": "assistant", "content": draft},
                {"role": "user", "content": _correction(problems)},
            ]
            draft = None
        return None, rejected

    def summarize(self) -> Answer:
        payload = kpi.summary_payload(self.daily, self.config.kpi)
        messages = [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ]
        try:
            text, rejected = self._verified_reply(messages, payload)
        except LLMError as error:
            return Answer(render_summary(payload), "fallback", note=str(error))
        if text is None:
            return Answer(
                render_summary(payload),
                "fallback",
                rejected=rejected,
                note="The model's summary failed verification, so this one was built by code.",
            )
        return Answer(text, "model", rejected=rejected)

    def ask(self, question: str) -> Answer:
        answer = self._answer(question)
        if answer.source != "none":
            self.history.append((question, answer.text))
        return answer

    def _initial_messages(self, question: str) -> list:
        months = kpi.available_months(self.daily)
        system = QA_PROMPT.format(
            plants=", ".join(self.tools.plants), first=months[0], last=months[-1]
        )
        messages = [{"role": "system", "content": system}]
        turns = self.config.assistant.history_turns
        for past_question, past_answer in self.history[-turns:] if turns else []:
            messages += [
                {"role": "user", "content": past_question},
                {"role": "assistant", "content": past_answer},
            ]
        messages.append({"role": "user", "content": question})
        return messages

    def _answer(self, question: str) -> Answer:
        messages = self._initial_messages(question)
        calls: list[ToolCall] = []
        draft = None
        nudged = False
        rounds = 0
        try:
            while rounds < self.config.assistant.max_tool_rounds:
                reply = self.model.chat(messages, tools=TOOL_SCHEMAS)
                if not reply.tool_calls:
                    if calls:
                        draft = reply.content
                        break
                    if nudged:
                        # Never show text that was written without looking at data.
                        return Answer(OUT_OF_SCOPE, "none")
                    nudged = True
                    messages.append({"role": "user", "content": NO_TOOL_NUDGE})
                    continue
                rounds += 1
                messages.append(reply)
                for call in reply.tool_calls:
                    name, arguments = call.function.name, dict(call.function.arguments or {})
                    result = self.tools.execute(name, arguments)
                    calls.append(ToolCall(name, arguments, result))
                    messages.append(
                        {"role": "tool", "tool_name": name, "content": json.dumps(result)}
                    )

            good = [c for c in calls if "error" not in c.result]
            if not good:
                text = calls[-1].result["error"] if calls else OUT_OF_SCOPE
                return Answer(text, "none", calls)

            data = [c.result for c in good]
            text, rejected = self._verified_reply(messages, data, draft)
        except LLMError as error:
            good = [c for c in calls if "error" not in c.result]
            if good:
                return Answer(self._render(good), "fallback", calls, note=str(error))
            return Answer(str(error), "none", calls)

        if text is None:
            return Answer(
                self._render(good),
                "fallback",
                calls,
                rejected,
                "The model's wording failed verification, so this answer was built by code.",
            )
        return Answer(text, "model", calls, rejected)

    @staticmethod
    def _render(calls: list[ToolCall]) -> str:
        return "\n\n".join(dict.fromkeys(render_result(c.name, c.result) for c in calls))
