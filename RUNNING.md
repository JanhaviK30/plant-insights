# Running Plant Insights on Windows

The project is in:

```powershell
$HOME\Downloads\plant-insights\plant-insights
```

## Start the app

Open PowerShell and run:

```powershell
Set-Location "$HOME\Downloads\plant-insights\plant-insights"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true
```

Leave that PowerShell window open. Visit [http://localhost:8501](http://localhost:8501).
To stop the app, go back to that window and press **Ctrl+C**.

Ollama must also be running. It usually stays in the Windows notification area. Check it
with:

```powershell
ollama list
```

If Ollama is not running, open the Ollama app. If needed, start it in a separate PowerShell
window with `ollama serve`.

## Use the page

- The top section shows a summary. The left side shows whether the local model is ready.
- Expand **Scorecard and trends** to see a table or monthly chart.
- Type a question in **Ask about the plants**, or click one of the sample-question buttons.
- Expand **Data used** under an answer to see the tool call and the exact data it returned.
- Use **Reset chat and summary** to clear the conversation and make a fresh summary.

Try these questions:

1. `Which plant has the most downtime?`
2. `Compare Plant Alpha and Plant Delta`
3. `Is Plant Charlie's target attainment getting worse over time?`
4. `Which two plants waste the most material?`
5. `How did Plant Echo do in 2025-07?`

The number check does not catch every wrong comparison or direction. For important answers,
check the **Data used** details rather than relying only on the model's wording.

## Enable AI chat on Streamlit Community Cloud

The default local model uses Ollama on this laptop. A Streamlit Cloud app cannot reach that
local Ollama server. This project also supports Gemini:

1. Get an API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Update the connected GitHub repository with the current project files, including
   `requirements.txt`.
3. In Streamlit Community Cloud, open **Manage app → Settings → Secrets** and add:

   ```toml
   MODEL_PROVIDER = "gemini"
   GEMINI_MODEL = "gemini-4-hydrogen"
   GEMINI_API_KEY = "your-key"
   ```

4. Save the settings and let Streamlit restart the app. The sidebar should report that the
   Gemini API key is configured. The first model request checks that the key and model can
   actually be used.

Never commit the API key to GitHub or paste it into chat. Gemini requests send the user's
question and relevant KPI tool results to Google. Check current API quotas and pricing;
free usage, if available for your account, may be limited.

## Command line

Run these commands from the project folder. Use the project's Python directly; you do not
need to activate the virtual environment or change PowerShell's execution policy.

```powershell
Set-Location "$HOME\Downloads\plant-insights\plant-insights"
.\.venv\Scripts\python.exe -m plant_insights.cli --help
```

Commands:

```powershell
# Print the scorecard; no model is needed
.\.venv\Scripts\python.exe -m plant_insights.cli kpis
.\.venv\Scripts\python.exe -m plant_insights.cli kpis --period 2025-Q3

# Use the local model
.\.venv\Scripts\python.exe -m plant_insights.cli summary
.\.venv\Scripts\python.exe -m plant_insights.cli ask "Which plant has the most downtime?"

# Create the database only when it is missing
.\.venv\Scripts\python.exe -m plant_insights.cli generate

# Run tests, lint, or the real-model evaluation
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe evals\run_evals.py
```

`--period` accepts `all`, a month such as `2025-07`, or a quarter such as `2025-Q3`.
Use `--config path\to\config.yaml` before the command to choose another configuration file.
`generate --force` replaces the database; do not use it unless you intend to replace your
current data.

## Common problems

- **Ollama is unavailable:** Open the Ollama app, or run `ollama serve` in a separate
  PowerShell window. Check with `ollama list`.
- **The model is missing:** Run `ollama pull qwen2.5:3b`.
- **PowerShell says an executable is blocked:** On this laptop, Windows Application Control
  blocked generated `.exe` launchers. Use `.\.venv\Scripts\python.exe -m pytest`,
  `.\.venv\Scripts\python.exe -m plant_insights.cli ...`, or
  `.\.venv\Scripts\python.exe -m streamlit ...`. Do not change execution policy.
- **The page does not open or port 8501 is busy:** Check that the Streamlit terminal is
  still running. Or use another port:

  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8502
  ```

  Then visit `http://localhost:8502`.
- **Python reports a missing package:** From the project folder, run
  `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"`.
- **An answer seems wrong:** Expand **Data used** to inspect the selected tool, its
  arguments, and its result. The number check does not catch every wrong plant/metric
  association or reverse comparison direction.
