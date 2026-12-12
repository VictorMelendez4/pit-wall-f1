# Pit Wall F1 — Race Strategy & Tyre Degradation Simulator

[![CI](https://github.com/VictorMelendez4/pit-wall-f1/actions/workflows/ci.yml/badge.svg)](https://github.com/VictorMelendez4/pit-wall-f1/actions/workflows/ci.yml)

Interactive Formula 1 race strategy simulator built with **Python, FastF1, scikit-learn, Plotly, and Streamlit**. It models fuel-corrected tyre degradation per compound from real telemetry, estimates green-flag pit stop loss, optimises 1-stop and 2-stop dry-race strategies (including Safety Car windows), and evaluates undercut potential.

> **Resumen en español:** Simulador interactivo de estrategia de Fórmula 1 con datos reales vía **FastF1**. Modela el desgaste de llantas corregido por combustible para cada compuesto, calcula la pérdida en pits, optimiza estrategias de 1 y 2 paradas (con opción de Safety Car) y analiza ventanas de *undercut*. Incluye modo demo instantáneo sin descargas.

---

## Architecture

```mermaid
flowchart LR
  A["FastF1 Telemetry / Demo Dataset"] --> B["pitwall/data.py<br/>Lap Cleaning & Pit Loss"]
  B --> C["pitwall/degradation.py<br/>Fuel-Corrected Huber Model"]
  C --> D["pitwall/strategy.py<br/>Simulator, Optimiser & Undercut"]
  D --> E["pitwall/charts.py + app.py<br/>Interactive Streamlit Pit Wall"]
```

## Key Features

- **Fuel-Corrected Tyre Degradation:** Normalises driver pace offsets and fuel burn (~0.035 s/lap), then fits robust linear degradation curves (`HuberRegressor`) per slick compound (`SOFT`, `MEDIUM`, `HARD`).
- **Pit Stop Loss Estimation:** Computes median green-flag pit loss directly from in-lap and out-lap deltas.
- **Strategy Optimiser (1-Stop & 2-Stop):** Grid-searches valid dry-race compound sequences (enforcing the 2-compound FIA regulation) with optional Safety Car pit-loss discount.
- **Custom Strategy Builder:** Build any 1-stop or 2-stop plan and compare its lap-by-lap gap against the optimal strategies.
- **Undercut Calculator & Actual Stints:** Quantifies cumulative undercut gain over 1–5 laps and visualises actual driver stint timelines.
- **Instant Demo Mode + Live FastF1:** Works immediately out of the box with a deterministic Mexico City GP dataset, or loads any real 2022–2025 Grand Prix from FastF1 with local caching.

---

## Quick Start

### Option 1 — Docker Compose (recommended)

```bash
git clone https://github.com/VictorMelendez4/pit-wall-f1.git
cd pit-wall-f1
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501).

### Option 2 — Local Python environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## Testing & Code Quality

```bash
ruff check .
pytest -v
```

GitHub Actions automatically runs linting (`ruff`) and the unit test suite (`pytest`) on every push and pull request.

## Project Structure

```text
├── app.py                     # Streamlit interactive UI
├── pitwall/
│   ├── __init__.py            # Constants & F1 compound colours
│   ├── data.py                # FastF1 loader, green-flag filtering, pit loss
│   ├── degradation.py         # Fuel-corrected HuberRegressor tyre models
│   ├── strategy.py            # Lap-by-lap simulator, optimiser & undercut
│   ├── sample_data.py         # Deterministic offline demo race
│   └── charts.py              # Plotly visualisations
├── tests/
│   └── test_pitwall.py        # Core pipeline & chart unit tests
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## License

MIT
