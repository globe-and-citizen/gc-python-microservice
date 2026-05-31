# Python Microservice: Pay-To-Play Probability Engine

This FastAPI microservice reproduces the calculation flow in `Calc_Pay-To-Play_MarcEdit.xlsx` and exposes it as JSON for a Go API gateway and frontend.

## Architecture Flow

1. Frontend sends market inputs to the Go backend.
2. Go backend forwards payload to this Python service.
3. Python service computes Bayesian-corrected joint probabilities and pay-to-play matrix.
4. Go backend returns structured JSON to frontend for rendering.

## What Is Replicated From Excel

The service maps the workbook logic from:

- `Bayesian Correction` sheet: conditional and joint probability math (`D26:E27`, `P20:Q21` style logic).
- `Pay-To-Play` sheet:
  - payout construction (`Y7`, `Z7`, `Y8`, `Z8`)
  - scenario payouts (`I37`, `D38`, `P37`, `U38`)
  - expected value decomposition (`I30`, `J30`, `I31`, `J31`, `J28`)
  - full matrix family (`C4:W24`) generated from the same formula pattern.

## API

### `GET /health`

Simple health check.

### `POST /calculate-matrix`

Request body:

```json
{
  "event_x_name": "Event X",
  "event_y_name": "Event Y",
  "prob_event_x_yes": 0.4,
  "prob_event_y_yes": 0.79,
  "capital": 100,
  "guard_bet": 10,
  "prob_event_y_yes_given_x_no": 1.0,
  "prob_event_y_yes_given_x_yes": 0.58,
  "matrix_step": 0.05
}
```

Legacy request keys are still accepted for backward compatibility:

- `p_x1`, `p_y1`
- `p_no_invasion_given_no_clash`, `p_no_invasion_given_yes_clash`

Response includes:

- `probabilities` (marginal, conditional, joint)
- `payout_snapshot` (scenario payouts and expected value)
- `matrix_axes`
- `allocation_matrix` (flat list for table rendering)
- `matrix_grid` (2D matrix)

Example response snippet:

```json
{
  "probabilities": {
    "event_labels": {
      "event_x": "Event X",
      "event_y": "Event Y"
    },
    "marginal": {
      "p_x1": 0.4,
      "p_x0": 0.6,
      "p_y1": 0.79,
      "p_y0": 0.21
    },
    "conditional": {
      "p_y1_given_x0": 1.0,
      "p_y1_given_x1": 0.58,
      "p_y0_given_x0": 0.0,
      "p_y0_given_x1": 0.42
    }
  },
  "matrix_axes": {
    "row_event_y_yes_probabilities": [1.0, 0.95, 0.9],
    "col_event_x_yes_probabilities": [0.0, 0.05, 0.1]
  },
  "allocation_matrix": [
    {
      "row_event_y_yes_prob": 0.95,
      "col_event_x_yes_prob": 0.85,
      "payout": 29.477848
    }
  ]
}
```

Matrix entries now use generic keys:

- `row_event_y_yes_prob`
- `col_event_x_yes_prob`

Matrix axis entries now use generic keys:

- `row_event_y_yes_probabilities`
- `col_event_x_yes_probabilities`

Legacy matrix keys are also included for backward compatibility:

- `row_no_invasion_prob`
- `col_clash_prob`

Legacy matrix axis keys are also included for backward compatibility:

- `row_no_invasion_probabilities`
- `col_clash_probabilities`

### `POST /beta-regression`

Runs a beta regression using CSV text exported from Search Polymarket Markets.

Request body:

```json
{
  "csv_text": "\"Date (UTC)\",\"Timestamp (UTC)\",\"...\"",
  "x_column": "US x Cuba military clash in 2026? ... (Yes)",
  "y_column": "Will the U.S. invade Cuba in 2026? ... (Yes)",
  "start_date": "2026-03-01",
  "end_date": "2026-05-26"
}
```

Response includes:

- `scatter_points` for plotting observations
- `regression_curve` with mean and 95% bounds
- `predictions_at` for fixed x values (`0, 0.25, 0.5, 0.75, 1`)
- `summary` metrics (`intercept_x0`, `intercept_x1`, `pseudo_r_squared`, etc.)

This endpoint does not alter export format; it consumes the existing CSV schema with required columns:

- `Date (UTC)`
- `Timestamp (UTC)`

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Run With Docker

Build the container from `python-microservice`:

```bash
docker build -t pay-to-play-engine .
```

Run it locally:

```bash
docker run --rm -p 8080:8080 pay-to-play-engine
```

The container starts the API with:

```bash
uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}
```

## Deploy To Google Cloud Run

From `python-microservice`, build and push the image with Google Cloud Build:

```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/pay-to-play-engine
```

Deploy it to Cloud Run:

```bash
gcloud run deploy pay-to-play-engine \
  --image gcr.io/PROJECT_ID/pay-to-play-engine \
  --platform managed \
  --region REGION \
  --allow-unauthenticated
```

After deployment, Cloud Run injects the `PORT` environment variable automatically.

Open docs at:

- `http://127.0.0.1:8000/docs`

## Backtest Against Excel

Use the script below to compare the engine output against cached values in the Excel workbook.

It checks:

- Key payout cells: `I37`, `D38`, `P37`, `U38`, `J28`
- Full matrix range: `C4:W24`

Run from `python-microservice`:

```bash
python scripts/backtest_excel.py --workbook "../Calc_Pay-To-Play_MarcEdit.xlsx"
```

Optional tolerance override:

```bash
python scripts/backtest_excel.py --workbook "../Calc_Pay-To-Play_MarcEdit.xlsx" --tol 1e-4
```

If mismatches exist, the script prints exact expected/actual/delta values and exits non-zero.
