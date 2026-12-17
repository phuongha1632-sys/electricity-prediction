from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_COL = "Energy_Consumption_kWh"
DROP_COLS = {"Date", "Household_ID", TARGET_COL}


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in df.columns
        if col not in DROP_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    return {
        "MAE": float(mean_absolute_error(y_t, y_p)),
        "RMSE": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "R2": float(r2_score(y_t, y_p)),
    }


# =====================================================================
# 1. TỰ CÀI ĐẶT THUẬT TOÁN: NORMAL EQUATION & GRADIENT DESCENT
# =====================================================================
def _add_bias_column(X: np.ndarray) -> np.ndarray:
    ones = np.ones((X.shape[0], 1), dtype=float)
    return np.hstack([ones, X])


def _standardize_for_gd(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa riêng trên X_train để Gradient Descent hội tụ ổn định, tránh rò rỉ test."""
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std


def scratch_fit_normal_equation(
    X: np.ndarray, y: np.ndarray, alpha: float = 0.0
) -> np.ndarray:
    """
    Cách 1: Normal Equation (nghiệm đóng).
    - alpha = 0.0: Linear Regression (OLS)
    - alpha > 0.0: Ridge Regression (L2, không phạt bias w_0)
    """
    if alpha < 0:
        raise ValueError("alpha phải >= 0.")
    X_arr = np.asarray(X, dtype=float)
    y_col = np.asarray(y, dtype=float).reshape(-1, 1)
    X_aug = _add_bias_column(X_arr)

    reg_diag = np.eye(X_aug.shape[1], dtype=float)
    reg_diag[0, 0] = 0.0  # Không phạt bias

    lhs = X_aug.T @ X_aug + float(alpha) * reg_diag
    rhs = X_aug.T @ y_col
    weights = np.linalg.pinv(lhs) @ rhs
    return weights.ravel()


def scratch_fit_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.0,
    lr: float = 0.01,
    n_iters: int = 2000,
) -> np.ndarray:
    """
    Cách 2: Batch Gradient Descent.
    - alpha = 0.0: Linear Regression
    - alpha > 0.0: Ridge Regression (L2, không phạt bias w_0)
    """
    if alpha < 0:
        raise ValueError("alpha phải >= 0.")
    if lr <= 0 or n_iters <= 0:
        raise ValueError("lr và n_iters phải > 0.")

    X_arr = np.asarray(X, dtype=float)
    y_col = np.asarray(y, dtype=float).reshape(-1, 1)
    n_samples = X_arr.shape[0]
    X_aug = _add_bias_column(X_arr)

    weights = np.zeros((X_aug.shape[1], 1), dtype=float)
    reg_mask = np.ones((X_aug.shape[1], 1), dtype=float)
    reg_mask[0, 0] = 0.0  # Không phạt bias

    for _ in range(n_iters):
        preds = X_aug @ weights
        error = preds - y_col
        grad = (X_aug.T @ error) / n_samples
        if alpha > 0.0:
            grad = grad + (float(alpha) / n_samples) * (reg_mask * weights)
        weights = weights - float(lr) * grad

    return weights.ravel()


def scratch_predict(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    X_aug = _add_bias_column(X_arr)
    return (X_aug @ np.asarray(weights, dtype=float).reshape(-1, 1)).ravel()


# =====================================================================
# 2. CHIA DỮ LIỆU & CHẠY SO SÁNH SELF vs AUTO
# =====================================================================
def _prepare_clean_numeric_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if TARGET_COL not in df.columns:
        raise ValueError(f"Không tìm thấy cột mục tiêu: {TARGET_COL}")

    feature_cols = get_feature_cols(df)
    if not feature_cols:
        raise ValueError("Không có cột đặc trưng số hợp lệ để huấn luyện.")

    sub_df = df[feature_cols + [TARGET_COL]].dropna().copy()
    X = sub_df[feature_cols].to_numpy(dtype=float)
    y = sub_df[TARGET_COL].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, feature_cols


def self_train_and_evaluate_regression(
    df: pd.DataFrame,
    alpha: float = 1.0,
    lr: float = 0.01,
    n_iters: int = 2000,
    test_size: float = 0.2,
    random_state: int = 42,) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    X_train, X_test, y_train, y_test, feature_cols = _prepare_clean_numeric_split(
        df, test_size=test_size, random_state=random_state
    )
    X_train_gd, X_test_gd = _standardize_for_gd(X_train, X_test)

    runs = {
        "linear_regression_normal_eq": (
            scratch_fit_normal_equation(X_train, y_train, alpha=0.0),
            scratch_predict(
                X_test, scratch_fit_normal_equation(X_train, y_train, alpha=0.0)
            ),
        ),
        "ridge_normal_eq": (
            scratch_fit_normal_equation(X_train, y_train, alpha=alpha),
            scratch_predict(
                X_test, scratch_fit_normal_equation(X_train, y_train, alpha=alpha)
            ),
        ),
        "linear_regression_grad_descent": (
            scratch_fit_gradient_descent(
                X_train_gd, y_train, alpha=0.0, lr=lr, n_iters=n_iters
            ),
            scratch_predict(
                X_test_gd,
                scratch_fit_gradient_descent(
                    X_train_gd, y_train, alpha=0.0, lr=lr, n_iters=n_iters
                ),
            ),
        ),
        "ridge_grad_descent": (
            scratch_fit_gradient_descent(
                X_train_gd, y_train, alpha=alpha, lr=lr, n_iters=n_iters
            ),
            scratch_predict(
                X_test_gd,
                scratch_fit_gradient_descent(
                    X_train_gd, y_train, alpha=alpha, lr=lr, n_iters=n_iters
                ),
            ),
        ),
    }

    learned_weights: dict[str, np.ndarray] = {}
    rows = []
    for name, (weights, preds) in runs.items():
        learned_weights[name] = weights
        metrics = evaluate_predictions(y_test, preds)
        rows.append(
            {
                "mode": "self_scratch",
                "model": name,
                **metrics,
                "features": len(feature_cols),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(by="RMSE").reset_index(drop=True)
    return learned_weights, results_df

"""============================================================================================================="""
def auto_train_and_evaluate_regression(
    df: pd.DataFrame,
    alpha: float = 1.0,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame]:
    X_train, X_test, y_train, y_test, feature_cols = _prepare_clean_numeric_split(
        df, test_size=test_size, random_state=random_state
    )

    sklearn_models = {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=alpha),
    }

    trained_models = {}
    rows = []

    for name, estimator in sklearn_models.items():
        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics = evaluate_predictions(y_test, preds)
        trained_models[name] = pipe
        rows.append(
            {
                "mode": "auto_sklearn_scaled",
                "model": name,
                **metrics,
                "features": len(feature_cols),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(by="RMSE").reset_index(drop=True)
    return trained_models, results_df


def main() -> None:
    root = get_project_root()
    clean_csv = root / "data" / "processed" / "clean_data.csv"
    if not clean_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {clean_csv}")

    df = pd.read_csv(clean_csv)
    _, self_results = self_train_and_evaluate_regression(
        df, alpha=1.0, lr=0.01, n_iters=2000
    )
    _, auto_results = auto_train_and_evaluate_regression(df, alpha=1.0)

    comparison_df = (
        pd.concat([self_results, auto_results], ignore_index=True)
        .sort_values(by="RMSE")
        .reset_index(drop=True)
    )

    print("Danh sách cột đặc trưng đang dùng:")
    print(get_feature_cols(df))

    print("\nBảng so sánh self_scratch (Normal Eq & Gradient Descent) vs auto_sklearn_scaled:")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()