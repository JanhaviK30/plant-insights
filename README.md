# Plant Insights

Ask questions about manufacturing performance in plain English, answered by a **local or
hosted language model**, where **code does all the arithmetic** and checks the model's
numbers before you see them.

- Synthetic daily data for 5 plants over 12 months in SQLite
- KPI engine in pandas: target attainment, period-over-period change, material efficiency,
  downtime % and a composite score
- Enterprise summary written by `qwen2.5:3b` through [Ollama](https://ollama.com) by default;
  Gemini API is available for hosted deployments
- Follow-up Q&A with tool calling: `compare_plants`, `get_trend`, `top_n_plants`,
  `get_plant_detail`
- Number verification with retry and a deterministic fallback
- Streamlit chat UI, CLI, tests, CI and a model evaluation script

The default Ollama setup sends no prompts to a cloud model. If Gemini is selected, questions
and the relevant KPI tool results are sent to Google's Gemini API.

## Why it is built this way

A 3B model is poor at arithmetic and will state wrong numbers confidently. A prompt that
says "don't calculate" is a request, not a guarantee. So the guarantee lives in code:

1. Every derived value (gaps, changes, ranks, leaders) is computed in Python beforehand.
2. The model only chooses a tool and words the result.
3. Every number in the reply must match one in the tool results (rounding allowed).
4. A failing reply gets one retry, then is replaced by text built directly from the data.
5. A reply written without calling any tool is never shown.

```mermaid
flowchart LR
    DB[(SQLite)] --> KPI[KPI engine<br/>pandas]
    Q[Question] --> LLM[qwen2.5:3b]
    LLM -- tool call --> T[Tools<br/>validate arguments]
    T --> KPI
    KPI -- JSON --> LLM
    LLM -- draft --> V{Numbers in<br/>the data?}
    V -- yes --> A[Answer]
    V -- no, retry once --> LLM
    V -- still no --> F[Code-built answer] --> A
```

## Quick start

Needs Python 3.10+ and [Ollama](https://ollama.com/download).
For the full Windows guide, see [RUNNING.md](RUNNING.md).

### Windows PowerShell

From the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe -m plant_insights.cli generate
.\.venv\Scripts\python.exe -m plant_insights.cli kpis
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true
```

Create the database only if `data\plant_insights.db` is missing. On this laptop, Windows
Application Control blocked the generated `plant-insights.exe` and `pytest.exe` launchers.
Using `python.exe -m ...` works without changing PowerShell's execution policy.

Open `http://localhost:8501` while Streamlit is running. Stop it with **Ctrl+C** in that
PowerShell window.

### Linux/macOS

```bash
ollama pull qwen2.5:3b

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

plant-insights generate      # create data/plant_insights.db
streamlit run app.py
```

If Ollama is not running, the app still shows the scorecard, charts and a code-built summary.
After starting Ollama, press **Reset chat and summary**.

### Command line

Windows PowerShell (from the project folder):

```powershell
.\.venv\Scripts\python.exe -m plant_insights.cli kpis --period 2025-Q3
.\.venv\Scripts\python.exe -m plant_insights.cli summary
.\.venv\Scripts\python.exe -m plant_insights.cli ask "Which plant has the most downtime?"
```

Linux/macOS:

```bash
plant-insights kpis --period 2025-Q3     # no model needed
plant-insights summary
plant-insights ask "Which plant has the most downtime?"
```

## KPI definitions

All ratios are computed from sums over the period, not as averages of daily percentages.

| KPI | Formula |
|---|---|
| Target attainment % | production / target × 100 |
| Material efficiency % | production × standard kg per unit / raw material kg × 100 |
| Downtime % | downtime hours / (24 × recorded days) × 100 |
| Period-over-period | change against the previous month or quarter, in percentage points; production is compared per day |
| Composite score (0–100) | 50% attainment + 30% efficiency + 20% availability |

For the score, attainment is scaled from 70% (zero) to 105% (full), efficiency from 75% to
98%, and availability falls from full at no downtime to zero at 15% downtime. Fixed scales
mean one plant's score does not change because another plant did. The weights and bounds are
judgement calls, not an industry standard, and are set in `config.yaml`.

## Synthetic data

Seeded, so everyone gets the same rows. Each plant has a pattern to discover:

| Plant | Pattern |
|---|---|
| Alpha | steady and strong |
| Bravo | improving through the year |
| Charlie | declining through the year |
| Delta | meets targets but wastes material |
| Echo | breakdown in July |

## Configuration

`config.yaml` sets the provider and model name, the database path, generator settings, KPI
weights and retry limits. `MODEL_PROVIDER`, `GEMINI_MODEL`, `GEMINI_API_KEY`, `OLLAMA_MODEL`,
`OLLAMA_HOST` and `PLANT_INSIGHTS_CONFIG` can configure the app through environment variables.

### Deploying with Gemini on Streamlit Community Cloud

The hosted app cannot reach Ollama on your laptop. To enable its chat, deploy the current
code and add these entries under **Manage app → Settings → Secrets**. Get an API key from
[Google AI Studio](https://aistudio.google.com/apikey); do not put it in GitHub or source
files.

```toml
MODEL_PROVIDER = "gemini"
GEMINI_MODEL = "gemini-4-hydrogen"
GEMINI_API_KEY = "paste-your-key-here"
```

The Gemini API uses provider quotas and may incur charges. Check Google's current pricing
and limits. The app keeps KPI arithmetic in Python, but sends the user's question and tool
results to the selected model provider.

To use your own data, set `data.db_path` to a SQLite file with this schema and set
`auto_generate: false`:

```sql
plants(plant_id, name)
daily_metrics(plant_id, date, production_units, target_units, raw_material_kg, downtime_hours)
```

The database is opened read-only. Name matching expects names like `Plant X` or any unique
full name, and material efficiency assumes one standard material weight per unit.

## Testing

```bash
make test    # unit tests, no model needed
make lint
make evals   # needs Ollama
```

Unit tests use scripted model replies, so they test the program's behaviour, not the model's
quality. One test cross-checks the pandas KPIs against separate SQL.

`evals/run_evals.py` measures the real model on 15 questions: tool choice, arguments, how
often the first draft passes verification, fallback rate and latency.

### Results

Measured on Windows 11 with the laptop below. The baseline is before the prompt and tool
description changes made during Windows setup; the final run is after those changes.

| Metric / hardware | Baseline | Final / laptop |
|---|---:|---:|
| Correct tool | 14 / 15 | 15 / 15 |
| Correct tool and arguments | 13 / 15 | 15 / 15 |
| Verified on first draft | 13 / 15 | 15 / 15 |
| Fell back to code-built answer | 2 / 15 | 0 / 15 |
| Mean latency | 13.2 s | 13.5 s |
| Model | qwen2.5:3b | qwen2.5:3b |
| Operating system | – | Windows 11 Home Single Language |
| Processor | – | Intel Core Ultra 5 225H |
| RAM | – | 15.4 GB |
| C: free space before model pull | – | 776.9 GB |
| C: free space after setup | – | 776.2 GB |

## Limitations

The number check reduces wrong answers; it does not prove an answer is right.

- A correct number attached to the wrong plant or metric is not detected.
- Direction words and comparisons ("rose", "fell", "better", "worse") are not checked.
- The evaluation measures tool choice, arguments and number verification; it does not
  measure whether the model's explanation correctly interprets every result. Check the
  **Data used** details in the UI when a comparison or direction matters.
- Quantities in words ("twice as much", "three plants") are not checked.
- The model can pick the wrong tool or period. Open **Data used** in the UI to see what ran.
- Valid wording such as "0.45 million" is rejected, which costs a retry.
- Single user, local use; no authentication.

## Project layout

```
app.py                    Streamlit UI
config.yaml               model, data source, KPI settings
src/plant_insights/
  database.py             schema, synthetic data, loading
  kpi.py                  all business arithmetic
  tools.py                tool schemas, argument validation, execution
  assistant.py            summary and tool-calling loop
  grounding.py            number and plant-name verification
  render.py               code-built fallback text
  llm.py                  Ollama wrapper
  cli.py, config.py
tests/                    pytest suite
evals/                    live-model evaluation
```
