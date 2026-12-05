"""Streamlit chat UI.  Run with:  streamlit run app.py"""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from plant_insights import kpi
from plant_insights.assistant import Answer, PlantAssistant
from plant_insights.config import load_config
from plant_insights.database import load_or_create
from plant_insights.llm import create_model

EXAMPLES = [
    "Which plant has the most downtime?",
    "Compare Plant Alpha and Plant Charlie",
    "Is Plant Bravo's target attainment improving?",
    "How did Plant Echo do in 2025-07?",
]


@st.cache_resource
def load_resources(
    provider: str | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
):
    config = load_config()
    if provider or model_name:
        config = replace(
            config,
            model=replace(
                config.model,
                provider=provider or config.model.provider,
                name=model_name or config.model.name,
            ),
        )
    return config, load_or_create(config), create_model(config.model, api_key)


def _streamlit_secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except FileNotFoundError:
        return None
    return str(value) if value else None


def show_answer(answer: Answer) -> None:
    st.markdown(answer.text)
    if answer.source == "model":
        st.caption("✅ Numbers checked against the data")
    elif answer.source == "fallback":
        st.caption(f"⚙️ Built by code from the data. {answer.note}")
    if answer.tool_calls:
        with st.expander("Data used"):
            for call in answer.tool_calls:
                st.code(f"{call.name}({call.arguments})", language="python")
                st.json(call.result, expanded=False)


def sidebar(model) -> None:
    with st.sidebar:
        ready, message = model.status()
        (st.success if ready else st.warning)(message)
        if st.button("Reset chat and summary"):
            st.session_state.clear()
            st.rerun()


def scorecard(config, daily) -> None:
    with st.expander("Scorecard and trends"):
        months = kpi.available_months(daily)
        left, right = st.columns(2)
        period = left.selectbox("Scorecard period", ["all", *reversed(months)])
        metric = right.selectbox(
            "Monthly trend", list(kpi.METRICS), format_func=lambda m: kpi.METRICS[m][0].title()
        )
        table = kpi.plant_kpis(daily, config.kpi, period)
        st.dataframe(
            table[["plant", *kpi.METRICS]].round(1),
            hide_index=True,
            width="stretch",
            column_config={
                "plant": "Plant",
                "composite_score": "Score",
                "attainment_pct": "Attainment %",
                "material_efficiency_pct": "Material eff. %",
                "downtime_pct": "Downtime %",
                "production_units": "Units",
            },
        )
        monthly = kpi.monthly_kpis(daily, config.kpi)
        st.line_chart(monthly.pivot(index="month", columns="plant", values=metric))


def main() -> None:
    st.set_page_config(page_title="Plant Insights", page_icon="🏭", layout="wide")
    st.title("🏭 Plant Insights")
    st.caption("Synthetic data · local or hosted model · every number verified or built by code")

    config, daily, model = load_resources(
        provider=_streamlit_secret("MODEL_PROVIDER"),
        model_name=_streamlit_secret("GEMINI_MODEL"),
        api_key=_streamlit_secret("GEMINI_API_KEY"),
    )
    sidebar(model)

    state = st.session_state
    if "assistant" not in state:
        state.assistant = PlantAssistant(daily, config, model)
        state.chat = []
    if "summary" not in state:
        with st.spinner("Writing the enterprise summary..."):
            state.summary = state.assistant.summarize()

    st.subheader("Enterprise summary")
    show_answer(state.summary)
    scorecard(config, daily)
    st.divider()
    st.subheader("Ask a follow-up")

    clicked = None
    columns = st.columns(2)
    for index, example in enumerate(EXAMPLES):
        if columns[index % 2].button(example, width="stretch"):
            clicked = example

    for question, answer in state.chat:
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            show_answer(answer)

    question = st.chat_input("Ask about the plants") or clicked
    if question:
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            with st.spinner("Looking up the data..."):
                answer = state.assistant.ask(question)
            show_answer(answer)
        state.chat.append((question, answer))


main()
