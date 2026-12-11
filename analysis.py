import argparse
import csv
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

from scipy.stats import linregress


DATA_DIR = Path(__file__).resolve().parent / "data"
DEMO_SLOPE = 0.5


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_measurements(path):
    rows = []
    for line, row in enumerate(read_csv(path), start=2):
        try:
            order = int(row["order"])
            weight = float(row["weight_kg"])
            body_fat = float(row["body_fat_pct"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}, строка {line}: нужны order, weight_kg и body_fat_pct") from error

        if not isfinite(weight) or weight <= 0 or not 0 <= body_fat <= 100:
            raise ValueError(f"{path}, строка {line}: проверьте вес и процент жира")
        rows.append((order, weight, body_fat))

    if len(rows) < 3:
        raise ValueError(f"{path}: нужны хотя бы три замера")
    if len({order for order, _, _ in rows}) != len(rows):
        raise ValueError(f"{path}: значения order должны быть уникальными")
    return sorted(rows)


def metrics(actual, predicted):
    errors = [y - float(estimate) for y, estimate in zip(actual, predicted, strict=True)]
    squared_error = sum(error**2 for error in errors)
    average = mean(actual)
    total_variance = sum((y - average)**2 for y in actual)
    return {
        "mae_pp": mean(abs(error) for error in errors),
        "mse_pp2": squared_error / len(actual),
        "r2": 1 - squared_error / total_variance if total_variance else None,
    }


def fit(weights, body_fat):
    if len(set(weights)) < 2:
        raise ValueError("Для регрессии нужны хотя бы два разных значения веса")
    return linregress(weights, body_fat)


def analyze_measurements(rows):
    order, weights, body_fat = zip(*rows, strict=True)
    model = fit(weights, body_fat)
    analysis = {
        "n": len(rows),
        "weight_range_kg": [min(weights), max(weights)],
        "body_fat_range_pct": [min(body_fat), max(body_fat)],
        "repeated_weight_and_body_fat": len(rows) - len(set(zip(weights, body_fat, strict=True))),
        "model": {
            "slope_pp_per_kg": float(model.slope),
            "intercept_pp": float(model.intercept),
            "pearson_r": float(model.rvalue) if isfinite(model.rvalue) else None,
            "pearson_p_value": float(model.pvalue) if isfinite(model.pvalue) else None,
            "in_sample": metrics(body_fat, (model.slope * w + model.intercept for w in weights)),
        },
        "chronological_holdout": None,
    }
    if len(rows) >= 10:
        split = len(rows) - ceil(len(rows) * 0.2)
        train_weights, train_fat = weights[:split], body_fat[:split]
        if len(set(train_weights)) < 2:
            analysis["chronological_holdout"] = {
                "status": "skipped",
                "reason": "В обучающей части вес одинаковый",
            }
        else:
            train_model = fit(train_weights, train_fat)
            test_weights, test_fat = weights[split:], body_fat[split:]
            analysis["chronological_holdout"] = {
                "train_n": split,
                "test_n": len(rows) - split,
                "first_test_order": order[split],
                "linear_regression": metrics(
                    test_fat, (train_model.slope * w + train_model.intercept for w in test_weights)
                ),
                "training_mean_baseline": metrics(test_fat, [mean(train_fat)] * len(test_fat)),
            }
    return analysis


def analyze_experiment(measurements, path=DATA_DIR / "demo-experiment.csv"):
    unloaded, loaded = read_csv(path)
    initial_weight = float(unloaded["weight_kg"])
    final_weight = float(loaded["weight_kg"])
    initial_fat = float(unloaded["body_fat_pct"])
    final_fat = float(loaded["body_fat_pct"])
    weight_change = final_weight - initial_weight
    observed_change = final_fat - initial_fat
    slope = DEMO_SLOPE
    outside_range = None

    if measurements is not None:
        slope = measurements["model"]["slope_pp_per_kg"]
        minimum, maximum = measurements["weight_range_kg"]
        outside_range = any(not minimum <= weight <= maximum for weight in (initial_weight, final_weight))

    predicted_change = slope * weight_change
    return {
        "slope_source": "demo_assumption" if measurements is None else "fitted_measurements",
        "slope_pp_per_kg": slope,
        "added_load_kg": float(loaded["added_load_kg"]),
        "observed_weight_change_kg": round(weight_change, 4),
        "observed_body_fat_change_pp": round(observed_change, 4),
        "predicted_body_fat_change_pp": round(predicted_change, 4),
        "absolute_delta_error_pp": round(abs(predicted_change - observed_change), 4),
        "estimated_fat_mass_change_kg": round(
            (final_weight * final_fat - initial_weight * initial_fat) / 100, 4
        ),
        "outside_measurement_weight_range": outside_range,
    }


def run(measurements_path=None, experiment_path=DATA_DIR / "demo-experiment.csv"):
    if measurements_path is None:
        default_path = DATA_DIR / "demo-measurements.csv"
        if default_path.exists():
            measurements_path = default_path
    measurements = None
    if measurements_path is not None:
        measurements = analyze_measurements(read_measurements(measurements_path))
    return {"measurements": measurements, "experiment": analyze_experiment(measurements, experiment_path)}


def main():
    parser = argparse.ArgumentParser(description="Анализ показаний умных весов Xiaomi")
    parser.add_argument("--measurements", type=Path, help="Путь к CSV с исходными замерами")
    parser.add_argument("--experiment", type=Path, default=DATA_DIR / "demo-experiment.csv", help="CSV с двумя измерениями: до и после добавления груза")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.measurements, args.experiment), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
