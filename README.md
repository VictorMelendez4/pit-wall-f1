# Pit Wall F1 — Race Strategy & Tyre Degradation Simulator

[![CI](https://github.com/VictorMelendez4/pit-wall-f1/actions/workflows/ci.yml/badge.svg)](https://github.com/VictorMelendez4/pit-wall-f1/actions/workflows/ci.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=VictorMelendez4/pit-wall-f1&branch=main&mainModule=app.py)

Interactive Formula 1 race strategy simulator built with **Python, FastF1, scikit-learn, Plotly, and Streamlit**. It models fuel-corrected tyre degradation per compound from real telemetry, estimates green-flag pit stop loss, optimises 1-stop and 2-stop dry-race strategies (including Safety Car windows), evaluates undercut potential, exports strategy plans (CSV/JSON), and analyses driver race pace telemetry.

> **Resumen en español:** Simulador interactivo de estrategia de Fórmula 1 con datos reales vía **FastF1**. Modela el desgaste de llantas corregido por combustible para cada compuesto, calcula la pérdida en pits, optimiza estrategias de 1 y 2 paradas (con opción de Safety Car), analiza ventanas de *undercut*, exporta planes de carrera en CSV/JSON y compara el ritmo/consistencia de pilotos. Incluye 6 circuitos en modo demo instantáneo sin descargas.

---

## Screenshots

### Tyre Degradation Modelling
![Tyre Degradation](docs/screenshots/tyre_degradation.png)

### Strategy Optimiser & Safety Car Window
![Strategy Optimiser with Safety Car](docs/screenshots/strategy_optimiser_sc.png)

### Race Pace & Telemetry
![Race Pace Distribution](docs/screenshots/race_pace_telemetry.png)

---

## Architecture

```mermaid
flowchart LR
  A["FastF1 Telemetry / 6 Demo Circuits"] --> B["pitwall/data.py<br/>Lap Cleaning, Pit Loss & Pace Metrics"]
  B --> C["pitwall/degradation.py<br/>Fuel-Corrected Huber Model"]
  C --> D["pitwall/strategy.py<br/>Simulator, Optimiser, Undercut & Export"]
  D --> E["pitwall/charts.py + app.py<br/>Interactive Dark Pit Wall UI"]
```

## Key Features

- **Fuel-Corrected Tyre Degradation:** Normalises driver pace offsets and fuel burn (~0.035 s/lap), then fits robust linear degradation curves (`HuberRegressor`) per slick compound (`SOFT`, `MEDIUM`, `HARD`).
- **Pit Stop Loss Estimation:** Computes median green-flag pit loss directly from in-lap and out-lap deltas.
- **Strategy Optimiser (1-Stop & 2-Stop):** Grid-searches valid dry-race compound sequences (enforcing the 2-compound FIA regulation) with optional Safety Car pit-loss discount and shaded SC window visualisation.
- **Custom Strategy Builder & Export:** Build any 1-stop or 2-stop plan, compare its lap-by-lap gap against the optimal strategies, and export lap-by-lap **CSV** or structured **JSON** strategy plans.
- **Undercut Calculator & Actual Stints:** Quantifies cumulative undercut gain over 1–5 laps and visualises actual driver stint timelines with compound and lap labels.
- **Race Pace & Telemetry Tab:** Compares per-driver fastest lap, fuel-corrected median pace, consistency ($\sigma$), box-plot pace distributions, and interactive multi-driver lap-by-lap pace traces.
- **Instant Demo Mode (6 Circuits) + Live FastF1:** Works immediately out of the box with 6 deterministic circuits (**Mexico City, Silverstone, Monaco, Spa-Francorchamps, Monza, and Suzuka**), or loads any real 2022–2025 Grand Prix from FastF1 with local caching.

---

## Live Deployment — Streamlit Community Cloud (Free)

This repository is pre-configured for **Streamlit Community Cloud** (`.streamlit/config.toml` dark Pit Wall theme + `requirements.txt`):

1. Click the **Open in Streamlit** badge above (or open [share.streamlit.io](https://share.streamlit.io/) and click **Create app → Deploy a public app from GitHub**).
2. Select repository **`VictorMelendez4/pit-wall-f1`**, branch **`main`**, and main file **`app.py`**.
3. Click **Deploy!** — every push to `main` redeploys automatically.

*(Once deployed, replace the badge link above with your live `https://<your-app>.streamlit.app` URL.)*

---

## Quick Start (Local)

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
├── app.py                          # Streamlit interactive Pit Wall UI
├── .streamlit/
│   └── config.toml                 # Dark F1 Pit Wall theme configuration
├── pitwall/
│   ├── __init__.py                 # Constants & F1 compound colours
│   ├── data.py                     # FastF1 loader, cleaning, pit loss & pace metrics
│   ├── degradation.py              # Fuel-corrected HuberRegressor tyre models
│   ├── strategy.py                 # Simulator, optimiser, undercut & CSV/JSON export
│   ├── sample_data.py              # 6 deterministic offline demo circuits
│   └── charts.py                   # Dark-theme Plotly visualisations
├── tests/
│   └── test_pitwall.py             # Core pipeline, export, telemetry & chart tests
├── docs/
│   └── screenshots/                # App screenshots for README
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml        # Automated ruff + pytest CI
```

## License

MIT
