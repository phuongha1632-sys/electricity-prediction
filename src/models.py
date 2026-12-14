from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

TARGET_COL = "Energy_Consumption_kWh"
DROP_COLS = {"Date", "Household_ID", TARGET_COL}


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_models() -> dict:
    return {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": float(mae), "RMSE": rmse, "R2": r2}

#def self_train_and_evaluate_regression():


def auto_train_and_evaluate_regression(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame]:
    if TARGET_COL not in df.columns:
        raise ValueError(f"Không tìm thấy cột mục tiêu: {TARGET_COL}")

    feature_cols = [
        col
        for col in df.columns
        if col not in DROP_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not feature_cols:
        raise ValueError("Không có cột đặc trưng số hợp lệ để huấn luyện.")

    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    trained_models = {}
    rows = []

    for name, model in build_models().items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate_predictions(y_test, preds)
        trained_models[name] = model
        rows.append({"model": name, **metrics, "features": len(feature_cols)})

    results_df = pd.DataFrame(rows).sort_values(by="RMSE").reset_index(drop=True)
    return trained_models, results_df



def main() -> None:
    root = get_project_root()
    clean_csv = root / "data" / "processed" / "clean_data.csv"
    if not clean_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {clean_csv}")

    df = pd.read_csv(clean_csv)
    _, results_df = train_and_evaluate_regression(df)

    print("Danh sách cột đặc trưng đang dùng:")
    feature_cols = [c for c in df.columns if c not in DROP_COLS and pd.api.types.is_numeric_dtype(df[c])]
    print(feature_cols)

    print("\nBảng kết quả đánh giá trên tập test:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()