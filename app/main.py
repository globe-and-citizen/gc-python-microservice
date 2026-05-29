from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import AliasChoices, BaseModel, Field, model_validator

app = FastAPI(title="Prediction Market Probability Engine", version="1.0.0")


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


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/calculate-matrix", response_model=MarketCalculationsResponse)
def calculate_matrix(req: MarketCalculationsRequest) -> MarketCalculationsResponse:
    return calculate_engine(req)
