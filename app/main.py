from __future__ import annotations

from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AliasChoices, BaseModel, Field, model_validator
from scipy.stats import beta as beta_dist
from statsmodels.othermod.betareg import BetaModel

app = FastAPI(title="Prediction Market Probability Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MarketCalculationsRequest(BaseModel):
    event_x_name: str = Field("Event X")
    event_y_name: str = Field("Event Y")
    prob_event_x_yes: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="P(X=1)",
        validation_alias=AliasChoices("prob_event_x_yes", "p_x1"),
    )
    prob_event_y_yes: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="P(Y=1)",
        validation_alias=AliasChoices("prob_event_y_yes", "p_y1"),
    )
    capital: float = Field(100.0, gt=0.0, description="Total capital (Excel Y4)")
    guard_bet: float = Field(10.0, ge=0.0, description="Guard allocation in currency (Excel Y5)")
    prob_event_y_yes_given_x_no: float = Field(
        1.0,
        ge=0.0,
        le=1.0,
        description="P(Y=1|X=0). Logical statement input (Excel Y29 / Bayesian B16)",
        validation_alias=AliasChoices("prob_event_y_yes_given_x_no", "p_no_invasion_given_no_clash"),
    )
    prob_event_y_yes_given_x_yes: float = Field(
        0.58,
        ge=0.0,
        le=1.0,
        description="P(Y=1|X=1). Logical statement input (Excel Y31 / Bayesian B18)",
        validation_alias=AliasChoices("prob_event_y_yes_given_x_yes", "p_no_invasion_given_yes_clash"),
    )
    matrix_step: float = Field(0.05, ge=0.01, le=1.0)

    @model_validator(mode="after")
    def validate_guard_bet(self) -> "MarketCalculationsRequest":
        if self.guard_bet > self.capital:
            raise ValueError("guard_bet must be <= capital")
        return self


class MarketCalculationsResponse(BaseModel):
    probabilities: dict[str, Any]
    payout_snapshot: dict[str, float]
    pay_to_play_cells: list[dict[str, Any]]
    spreadsheet_details: dict[str, Any]
    matrix_axes: dict[str, list[float]]
    allocation_matrix: list[dict[str, float]]
    matrix_grid: list[list[float]]


class BetaRegressionRequest(BaseModel):
    csv_text: str = Field(..., min_length=1)
    x_column: str = Field(..., min_length=1)
    y_column: str = Field(..., min_length=1)
    start_date: str | None = None
    end_date: str | None = None
    max_scatter_points: int = Field(1500, ge=200, le=10000)
    grid_points: int = Field(200, ge=50, le=1000)


class BetaRegressionResponse(BaseModel):
    metadata: dict[str, Any]
    summary: dict[str, Any]
    scatter_points: list[dict[str, Any]]
    regression_curve: list[dict[str, Any]]
    predictions_at: list[dict[str, float]]


def _round(value: float, digits: int = 10) -> float:
    return float(np.round(float(value), digits))


def calculate_engine(req: MarketCalculationsRequest) -> MarketCalculationsResponse:
    # Input aliases matching spreadsheet semantics.
    p_x1 = req.prob_event_x_yes
    p_x0 = 1.0 - p_x1
    p_y1 = req.prob_event_y_yes
    p_y0 = 1.0 - p_y1

    cond_y1_given_x0 = req.prob_event_y_yes_given_x_no
    cond_y1_given_x1 = req.prob_event_y_yes_given_x_yes
    cond_y0_given_x0 = 1.0 - cond_y1_given_x0
    cond_y0_given_x1 = 1.0 - cond_y1_given_x1

    # Bayesian Correction sheet joint table (D26:E27 / P20:Q21 logic).
    p_joint_x0_y1 = cond_y1_given_x0 * p_x0
    p_joint_x1_y1 = cond_y1_given_x1 * p_x1
    p_joint_x0_y0 = cond_y0_given_x0 * p_x0
    p_joint_x1_y0 = cond_y0_given_x1 * p_x1

    joint_sum = p_joint_x0_y1 + p_joint_x1_y1 + p_joint_x0_y0 + p_joint_x1_y0
    if not np.isclose(joint_sum, 1.0, atol=1e-9):
        raise HTTPException(status_code=422, detail="Joint probabilities do not sum to 1.0")

    capital = req.capital
    guard_bet = req.guard_bet
    mm_bet = capital - guard_bet

    # Pay-To-Play Y/Z block payouts.
    y7 = guard_bet / p_x1 if p_x1 > 0 else 0.0
    z7 = mm_bet / p_y1 if p_y1 > 0 else 0.0
    y8 = y7 - guard_bet
    z8 = z7 - mm_bet

    # Payout corners from rows 37-38.
    win_lose_guard = z8 - guard_bet      # I37
    lose_win_mm = y8 - mm_bet            # D38
    win_win_middle = y8 + z8             # P37
    lose_lose = -guard_bet - mm_bet      # U38

    # Expected value from J28/J30/J31 decomposition.
    expected_value = (
        p_joint_x0_y1 * win_lose_guard
        + p_joint_x1_y1 * win_win_middle
        + p_joint_x0_y0 * lose_lose
        + p_joint_x1_y0 * lose_win_mm
    )

    # Matrix generation replicates C4:W24 formula family.
    step = req.matrix_step
    row_axis = np.arange(1.0, -1e-12, -step)  # Excel B4..B24
    col_axis = np.arange(0.0, 1.0 + 1e-12, step)  # Excel C25..W25

    y7_coeff = y7
    z7_coeff = z7
    grid = ((col_axis[np.newaxis, :] - p_x1) * y7_coeff) + ((row_axis[:, np.newaxis] - p_y1) * z7_coeff)

    matrix_df = pd.DataFrame(grid, index=row_axis, columns=col_axis)
    matrix_rows = []
    for y_prob in matrix_df.index:
        for x_prob in matrix_df.columns:
            matrix_rows.append(
                {
                    "row_event_y_yes_prob": _round(y_prob, 4),
                    "col_event_x_yes_prob": _round(x_prob, 4),
                    # Legacy keys for older consumers.
                    "row_no_invasion_prob": _round(y_prob, 4),
                    "col_clash_prob": _round(x_prob, 4),
                    "payout": _round(float(matrix_df.loc[y_prob, x_prob]), 6),
                }
            )

    probabilities = {
        "event_labels": {
            "event_x": req.event_x_name,
            "event_y": req.event_y_name,
        },
        "marginal": {
            "p_x1": _round(p_x1, 8),
            "p_x0": _round(p_x0, 8),
            "p_y1": _round(p_y1, 8),
            "p_y0": _round(p_y0, 8),
        },
        "conditional": {
            "p_y1_given_x0": _round(cond_y1_given_x0, 8),
            "p_y1_given_x1": _round(cond_y1_given_x1, 8),
            "p_y0_given_x0": _round(cond_y0_given_x0, 8),
            "p_y0_given_x1": _round(cond_y0_given_x1, 8),
        },
        "joint_table": {
            "x0_y1": _round(p_joint_x0_y1, 8),
            "x1_y1": _round(p_joint_x1_y1, 8),
            "x0_y0": _round(p_joint_x0_y0, 8),
            "x1_y0": _round(p_joint_x1_y0, 8),
            "sum": _round(joint_sum, 8),
        },
    }

    payout_snapshot = {
        "guard_bet": _round(guard_bet, 6),
        "money_maker_bet": _round(mm_bet, 6),
        "win_lose_guard": _round(win_lose_guard, 6),
        "lose_win_money_maker": _round(lose_win_mm, 6),
        "win_win_middle": _round(win_win_middle, 6),
        "lose_lose": _round(lose_lose, 6),
        "expected_value": _round(expected_value, 6),
    }

    pay_to_play_cells = [
        {
            "cell": "Y8",
            "name": "Guard position profit when Event X outcome wins",
            "formula": "(Y5/Y6)-Y5",
            "value": _round(y8, 6),
        },
        {
            "cell": "Z8",
            "name": "Money-maker position profit when Event Y outcome wins",
            "formula": "(Z5/Z6)-Z5",
            "value": _round(z8, 6),
        },
        {
            "cell": "Y11",
            "name": "Guard leg in scenario: X win, Y loss",
            "formula": "Y8",
            "value": _round(y8, 6),
        },
        {
            "cell": "Y12",
            "name": "Guard leg in scenario: X loss, Y win",
            "formula": "-Y5",
            "value": _round(-guard_bet, 6),
        },
        {
            "cell": "Y13",
            "name": "Guard leg in scenario: X win, Y win",
            "formula": "Y8",
            "value": _round(y8, 6),
        },
        {
            "cell": "Y15",
            "name": "Guard summary baseline",
            "formula": "literal",
            "value": 0.0,
        },
        {
            "cell": "Z11",
            "name": "Money-maker leg in scenario: X win, Y loss",
            "formula": "-Z5",
            "value": _round(-mm_bet, 6),
        },
        {
            "cell": "Z12",
            "name": "Money-maker leg in scenario: X loss, Y win",
            "formula": "Z8",
            "value": _round(z8, 6),
        },
        {
            "cell": "Z13",
            "name": "Money-maker leg in scenario: X win, Y win",
            "formula": "Z8",
            "value": _round(z8, 6),
        },
        {
            "cell": "Z15",
            "name": "Money-maker summary baseline",
            "formula": "Z8",
            "value": _round(z8, 6),
        },
        {
            "cell": "AA11",
            "name": "Combined payout in scenario: X win, Y loss",
            "formula": "Y11+Z11",
            "value": _round(lose_win_mm, 6),
        },
        {
            "cell": "AA12",
            "name": "Combined payout in scenario: X loss, Y win",
            "formula": "Y12+Z12",
            "value": _round(win_lose_guard, 6),
        },
        {
            "cell": "AA13",
            "name": "Combined payout in scenario: X win, Y win",
            "formula": "Y13+Z13",
            "value": _round(win_win_middle, 6),
        },
    ]

    automatic_bet_allocation = {
        "capital_total": _round(capital, 6),
        "hold_percentage": _round((p_x1 + p_y1) * 100, 4),
        "guard": {
            "label": req.event_x_name,
            "bet": _round(guard_bet, 6),
            "percentage": _round(p_x1 * 100, 4),
            "shares": _round(y7, 6),
            "earnings": _round(y8, 6),
        },
        "money_maker": {
            "label": req.event_y_name,
            "bet": _round(mm_bet, 6),
            "percentage": _round(p_y1 * 100, 4),
            "shares": _round(z7, 6),
            "earnings": _round(z8, 6),
        },
    }

    possible_outcomes = [
        {
            "name": "Win / Lose",
            "guard": _round(y8, 6),
            "money_maker": _round(-mm_bet, 6),
            "total": _round(lose_win_mm, 6),
            "joint_probability": _round(p_joint_x1_y0, 8),
            "expected_contribution": _round(lose_win_mm * p_joint_x1_y0, 6),
            "roi_percent": _round((lose_win_mm / capital) * 100, 4),
        },
        {
            "name": "Lose / Win",
            "guard": _round(-guard_bet, 6),
            "money_maker": _round(z8, 6),
            "total": _round(win_lose_guard, 6),
            "joint_probability": _round(p_joint_x0_y1, 8),
            "expected_contribution": _round(win_lose_guard * p_joint_x0_y1, 6),
            "roi_percent": _round((win_lose_guard / capital) * 100, 4),
        },
        {
            "name": "Win / Win",
            "guard": _round(y8, 6),
            "money_maker": _round(z8, 6),
            "total": _round(win_win_middle, 6),
            "joint_probability": _round(p_joint_x1_y1, 8),
            "expected_contribution": _round(win_win_middle * p_joint_x1_y1, 6),
            "roi_percent": _round((win_win_middle / capital) * 100, 4),
        },
        {
            "name": "Lose / Lose",
            "guard": _round(-guard_bet, 6),
            "money_maker": _round(-mm_bet, 6),
            "total": _round(lose_lose, 6),
            "joint_probability": _round(p_joint_x0_y0, 8),
            "expected_contribution": _round(lose_lose * p_joint_x0_y0, 6),
            "roi_percent": _round((lose_lose / capital) * 100, 4),
            "is_logically_impossible": bool(np.isclose(p_joint_x0_y0, 0.0, atol=1e-9)),
        },
    ]

    joint_probability_table = {
        "column_labels": {
            "x_no": f"No {req.event_x_name}",
            "x_yes": req.event_x_name,
        },
        "row_labels": {
            "y_yes": req.event_y_name,
            "y_no": f"No {req.event_y_name}",
        },
        "rows": [
            {
                "row_key": "y_yes",
                "x_no": _round(p_joint_x0_y1, 8),
                "x_yes": _round(p_joint_x1_y1, 8),
            },
            {
                "row_key": "y_no",
                "x_no": _round(p_joint_x0_y0, 8),
                "x_yes": _round(p_joint_x1_y0, 8),
            },
        ],
    }

    spreadsheet_details = {
        "automatic_bet_allocation": automatic_bet_allocation,
        "possible_outcomes": possible_outcomes,
        "expectation": {
            "expected_value": _round(expected_value, 6),
            "roi_percent": _round((expected_value / capital) * 100, 4),
        },
        "joint_probability_table": joint_probability_table,
    }

    response = MarketCalculationsResponse(
        probabilities=probabilities,
        payout_snapshot=payout_snapshot,
        pay_to_play_cells=pay_to_play_cells,
        spreadsheet_details=spreadsheet_details,
        matrix_axes={
            "row_event_y_yes_probabilities": [_round(v, 4) for v in row_axis.tolist()],
            "col_event_x_yes_probabilities": [_round(v, 4) for v in col_axis.tolist()],
            "row_no_invasion_probabilities": [_round(v, 4) for v in row_axis.tolist()],
            "col_clash_probabilities": [_round(v, 4) for v in col_axis.tolist()],
        },
        allocation_matrix=matrix_rows,
        matrix_grid=np.round(matrix_df.values, 6).tolist(),
    )

    return response


def _parse_optional_date_to_utc_seconds(value: str | None, end_of_day: bool) -> int | None:
    if not value:
        return None

    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        raise HTTPException(status_code=422, detail=f"Invalid date value: {value}")

    if end_of_day:
        parsed = parsed + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    return int(parsed.timestamp())


def _build_date_label_from_ts(ts_seconds: int) -> str:
    return pd.to_datetime(ts_seconds, unit="s", utc=True).strftime("%m-%d-%Y %H:%M")


def _parse_exported_compare_csv(csv_text: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(StringIO(csv_text))
    except Exception as exc:  # pragma: no cover - defensive parse handling
        raise HTTPException(status_code=422, detail=f"Unable to parse CSV text: {exc}") from exc

    required_columns = {"Date (UTC)", "Timestamp (UTC)"}
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=(
                "CSV is missing required export columns: "
                + ", ".join(missing)
                + ". Expected format from Search Polymarket Markets export."
            ),
        )

    df = df.copy()
    df["Timestamp (UTC)"] = pd.to_numeric(df["Timestamp (UTC)"], errors="coerce")
    df = df.dropna(subset=["Timestamp (UTC)"])
    if df.empty:
        raise HTTPException(status_code=422, detail="CSV has no valid timestamp rows.")

    df["Timestamp (UTC)"] = df["Timestamp (UTC)"].astype(int)
    return df


def _fit_beta_regression(req: BetaRegressionRequest) -> BetaRegressionResponse:
    df = _parse_exported_compare_csv(req.csv_text)

    x_column = req.x_column.strip()
    y_column = req.y_column.strip()
    if x_column not in df.columns or y_column not in df.columns:
        raise HTTPException(
            status_code=422,
            detail=f"Selected columns must exist in CSV. Missing: {[c for c in [x_column, y_column] if c not in df.columns]}",
        )

    if x_column in {"Date (UTC)", "Timestamp (UTC)"} or y_column in {"Date (UTC)", "Timestamp (UTC)"}:
        raise HTTPException(status_code=422, detail="Pick market probability columns for X and Y, not date/timestamp columns.")

    start_ts = _parse_optional_date_to_utc_seconds(req.start_date, end_of_day=False)
    end_ts = _parse_optional_date_to_utc_seconds(req.end_date, end_of_day=True)
    if start_ts is not None and end_ts is not None and end_ts < start_ts:
        raise HTTPException(status_code=422, detail="end_date must be greater than or equal to start_date.")

    total_rows = len(df)
    filtered = df[["Timestamp (UTC)", x_column, y_column]].copy()

    if start_ts is not None:
        filtered = filtered.loc[filtered["Timestamp (UTC)"] >= start_ts]
    if end_ts is not None:
        filtered = filtered.loc[filtered["Timestamp (UTC)"] <= end_ts]

    filtered[x_column] = pd.to_numeric(filtered[x_column], errors="coerce")
    filtered[y_column] = pd.to_numeric(filtered[y_column], errors="coerce")
    filtered_observations = filtered.dropna(subset=[x_column, y_column]).copy()

    filtered_model = filtered_observations.loc[
        filtered_observations[x_column].between(0.0, 1.0, inclusive="both")
        & filtered_observations[y_column].between(0.0, 1.0, inclusive="both")
    ].copy()

    if len(filtered_model) < 12:
        raise HTTPException(
            status_code=422,
            detail=(
                "Not enough valid rows to fit beta regression after filtering. "
                f"Need at least 12 points in [0,1]. "
                f"Observed rows after numeric cleanup: {len(filtered_observations)}; "
                f"rows in [0,1]: {len(filtered_model)}."
            ),
        )

    # Beta regression requires the response strictly inside (0,1).
    y_raw = filtered_model[y_column].to_numpy(dtype=float)
    y = np.clip(y_raw, 1e-6, 1.0 - 1e-6)
    x = filtered_model[x_column].to_numpy(dtype=float)

    exog = sm.add_constant(x, has_constant="add")
    model = BetaModel(y, exog)

    try:
        results = model.fit(maxiter=200, disp=False)
    except Exception as exc:  # pragma: no cover - numerical fit failure handling
        raise HTTPException(status_code=422, detail=f"Beta regression fit failed: {exc}") from exc

    params = np.asarray(results.params, dtype=float)
    if params.size < 2:
        raise HTTPException(status_code=422, detail="Beta regression fit returned insufficient model parameters.")

    x_grid = np.linspace(0.0, 1.0, req.grid_points)
    exog_predict = sm.add_constant(x_grid, has_constant="add")
    mu_predicted = np.asarray(results.predict(exog_predict), dtype=float)

    phi_est = float(np.exp(float(params[-1])))
    mu_safe = np.clip(mu_predicted, 1e-6, 1.0 - 1e-6)
    p_alpha = mu_safe * phi_est
    p_beta = (1.0 - mu_safe) * phi_est
    lower_bound = beta_dist.ppf(0.025, p_alpha, p_beta)
    upper_bound = beta_dist.ppf(0.975, p_alpha, p_beta)

    prediction_xs = [0.0, 0.25, 0.5, 0.75, 1.0]
    predictions_at: list[dict[str, float]] = []
    for x_value in prediction_xs:
        x_exog = np.array([[1.0, x_value]], dtype=float)
        predicted = float(results.predict(x_exog)[0])
        predictions_at.append({"x": x_value, "predicted_y": float(np.clip(predicted, 0.0, 1.0))})

    filtered_observations = filtered_observations.sort_values("Timestamp (UTC)").reset_index(drop=True)
    if len(filtered_observations) <= req.max_scatter_points:
        scatter_df = filtered_observations
    else:
        # Random sampling preserves the observation cloud shape better than time-stride sampling.
        scatter_df = filtered_observations.sample(n=req.max_scatter_points, random_state=42).sort_values("Timestamp (UTC)")
    scatter_points = [
        {
            "x": float(row[x_column]),
            "y": float(row[y_column]),
            "timestamp": int(row["Timestamp (UTC)"]),
            "date_utc": _build_date_label_from_ts(int(row["Timestamp (UTC)"])),
        }
        for _, row in scatter_df.iterrows()
    ]

    regression_curve = [
        {
            "x": float(x_grid[i]),
            "mean": float(mu_predicted[i]),
            "lower_95": float(lower_bound[i]),
            "upper_95": float(upper_bound[i]),
        }
        for i in range(len(x_grid))
    ]

    start_data_ts = int(filtered_observations["Timestamp (UTC)"].min())
    end_data_ts = int(filtered_observations["Timestamp (UTC)"].max())

    summary = {
        "sample_count": int(len(filtered_model)),
        "observation_count": int(len(filtered_observations)),
        "scatter_count": int(len(scatter_df)),
        "rows_dropped": int(total_rows - len(filtered_model)),
        "rows_outside_unit_interval": int(len(filtered_observations) - len(filtered_model)),
        "intercept_x0": float(predictions_at[0]["predicted_y"]),
        "intercept_x1": float(predictions_at[-1]["predicted_y"]),
        "pseudo_r_squared": float(results.prsquared),
        "log_likelihood": float(results.llf),
        "slope": float(params[1]),
        "precision_log": float(params[-1]),
        "precision_phi": float(phi_est),
        "start_timestamp": start_data_ts,
        "end_timestamp": end_data_ts,
        "start_date_utc": _build_date_label_from_ts(start_data_ts),
        "end_date_utc": _build_date_label_from_ts(end_data_ts),
    }

    metadata = {
        "x_column": x_column,
        "y_column": y_column,
        "required_columns": ["Date (UTC)", "Timestamp (UTC)", x_column, y_column],
        "filter": {
            "start_date": req.start_date,
            "end_date": req.end_date,
        },
    }

    return BetaRegressionResponse(
        metadata=metadata,
        summary=summary,
        scatter_points=scatter_points,
        regression_curve=regression_curve,
        predictions_at=predictions_at,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/calculate-matrix", response_model=MarketCalculationsResponse)
def calculate_matrix(req: MarketCalculationsRequest) -> MarketCalculationsResponse:
    return calculate_engine(req)


@app.post("/beta-regression", response_model=BetaRegressionResponse)
def beta_regression(req: BetaRegressionRequest) -> BetaRegressionResponse:
    return _fit_beta_regression(req)
