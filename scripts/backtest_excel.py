from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook

from app.main import MarketCalculationsRequest, calculate_engine


@dataclass
class ComparisonResult:
    label: str
    expected: float
    actual: float
    delta: float


def parse_numeric(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        normalized = value.strip().replace(" ", "").replace(",", ".")
        if not normalized:
            raise ValueError("empty numeric string")
        return float(normalized)
    raise ValueError(f"unsupported numeric cell type: {type(value).__name__}")


def close_enough(a: float, b: float, tol: float) -> bool:
    return math.isclose(a, b, abs_tol=tol, rel_tol=0.0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Backtest python engine output against Excel cached values.",
    )
    parser.add_argument("--workbook", required=True, help="Path to .xlsx workbook")
    parser.add_argument(
        "--sheet",
        default="Pay-To-Play",
        help="Workbook sheet that contains the matrix and payout cells",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-6,
        help="Absolute tolerance for value comparisons",
    )
    parser.add_argument(
        "--event-x",
        default="Event X",
        help="Label used for event_x_name in the request",
    )
    parser.add_argument(
        "--event-y",
        default="Event Y",
        help="Label used for event_y_name in the request",
    )
    args = parser.parse_args()

    workbook_path = Path(args.workbook).expanduser().resolve()
    if not workbook_path.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")

    wb = load_workbook(workbook_path, data_only=True)
    if args.sheet not in wb.sheetnames:
        raise ValueError(f"Sheet '{args.sheet}' not found. Available: {wb.sheetnames}")
    ws = wb[args.sheet]

    # Input mapping from workbook conventions used in the microservice README/comments.
    p_x1 = parse_numeric(ws["Y6"].value)
    p_y1 = parse_numeric(ws["Z6"].value)
    capital = parse_numeric(ws["Y4"].value)
    guard_bet = parse_numeric(ws["Y5"].value)
    p_y1_given_x0 = parse_numeric(ws["Y29"].value)
    p_y1_given_x1 = parse_numeric(ws["Y31"].value)

    # Derive step from column axis row (C25:W25).
    col_c = parse_numeric(ws["C25"].value)
    col_d = parse_numeric(ws["D25"].value)
    matrix_step = abs(col_d - col_c)
    if matrix_step == 0:
        matrix_step = 0.05

    req = MarketCalculationsRequest(
        event_x_name=args.event_x,
        event_y_name=args.event_y,
        prob_event_x_yes=p_x1,
        prob_event_y_yes=p_y1,
        capital=capital,
        guard_bet=guard_bet,
        prob_event_y_yes_given_x_no=p_y1_given_x0,
        prob_event_y_yes_given_x_yes=p_y1_given_x1,
        matrix_step=matrix_step,
    )

    response = calculate_engine(req)

    failures: list[ComparisonResult] = []

    # Compare key payout cells.
    payout_map = {
        "win_lose_guard (I37)": (parse_numeric(ws["I37"].value), response.payout_snapshot["win_lose_guard"]),
        "lose_win_money_maker (D38)": (
            parse_numeric(ws["D38"].value),
            response.payout_snapshot["lose_win_money_maker"],
        ),
        "win_win_middle (P37)": (parse_numeric(ws["P37"].value), response.payout_snapshot["win_win_middle"]),
        "lose_lose (U38)": (parse_numeric(ws["U38"].value), response.payout_snapshot["lose_lose"]),
        "expected_value (J28)": (parse_numeric(ws["J28"].value), response.payout_snapshot["expected_value"]),
    }

    for label, (expected, actual) in payout_map.items():
        delta = abs(expected - actual)
        if not close_enough(expected, actual, args.tol):
            failures.append(ComparisonResult(label=label, expected=expected, actual=actual, delta=delta))

    # Compare full matrix C4:W24 against response.matrix_grid.
    expected_matrix: list[list[float]] = []
    for row in ws.iter_rows(min_row=4, max_row=24, min_col=3, max_col=23):
        expected_matrix.append([parse_numeric(cell.value) for cell in row])

    actual_matrix = response.matrix_grid
    if len(expected_matrix) != len(actual_matrix):
        raise ValueError(
            f"Matrix row count mismatch: excel={len(expected_matrix)} api={len(actual_matrix)}"
        )

    for row_idx, (expected_row, actual_row) in enumerate(zip(expected_matrix, actual_matrix)):
        if len(expected_row) != len(actual_row):
            raise ValueError(
                f"Matrix col count mismatch at row {row_idx}: "
                f"excel={len(expected_row)} api={len(actual_row)}"
            )

        for col_idx, (expected, actual) in enumerate(zip(expected_row, actual_row)):
            delta = abs(expected - actual)
            if not close_enough(expected, actual, args.tol):
                label = f"matrix C4:W24 cell r{row_idx + 1} c{col_idx + 1}"
                failures.append(
                    ComparisonResult(
                        label=label,
                        expected=expected,
                        actual=actual,
                        delta=delta,
                    )
                )

    if failures:
        print(f"Backtest FAILED: {len(failures)} mismatches (tol={args.tol})")
        for mismatch in failures[:50]:
            print(
                f"- {mismatch.label}: expected={mismatch.expected:.8f} "
                f"actual={mismatch.actual:.8f} delta={mismatch.delta:.8f}"
            )
        if len(failures) > 50:
            print(f"... plus {len(failures) - 50} more mismatches")
        return 1

    print(
        "Backtest PASSED: matrix C4:W24 and payout cells "
        f"(I37, D38, P37, U38, J28) match within tol={args.tol}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
