from pathlib import Path
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def get_project_root() -> Path:
    # data/processed/processed.py -> parent(processed) -> parent(data) -> parent(consumptionElectricity_ml)
    return Path(__file__).resolve().parent.parent.parent


def load_raw_csv(raw_dir: Path) -> pd.DataFrame:
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy file .csv trong: {raw_dir}")
    raw_path = csv_files[0]
    print(f"Đọc file raw: {raw_path}")
    return pd.read_csv(raw_path, sep=None, engine="python")

def normalize_for_dl(
    df: pd.DataFrame,
    cols: tuple[str, ...] = ("Energy_Consumption_kWh", "Peak_Hours_Usage_kWh"),
    method: str = "minmax",
) -> pd.DataFrame:
    """Chuẩn hóa các cột tiêu thụ điện phục vụ Deep Learning."""
    dl_df = df.copy()
    target_cols = [c for c in cols if c in dl_df.columns]
    if not target_cols:
        raise ValueError(f"Không tìm thấy các cột cần chuẩn hóa: {cols}")

    if method == "minmax":
        scaler = MinMaxScaler()
        suffix = "_minmax"
    elif method == "standard":
        scaler = StandardScaler()
        suffix = "_std"
    else:
        raise ValueError("method chỉ hỗ trợ 'minmax' hoặc 'standard'.")

    scaled = scaler.fit_transform(dl_df[target_cols])
    for idx, col in enumerate(target_cols):
        dl_df[f"{col}{suffix}"] = scaled[:, idx]

    return dl_df

def process_electricity_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # 1. Chuẩn hóa ngày tháng & sắp xếp
    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"].astype(str).str.strip(), errors="coerce")
        data = data.dropna(subset=["Date"])

    if "Household_ID" in data.columns:
        data["Household_ID"] = data["Household_ID"].astype(str).str.strip()
        data = data.drop_duplicates(subset=["Household_ID", "Date"], keep="first")
        data = data.sort_values(["Household_ID", "Date"])
    elif "Date" in data.columns:
        data = data.drop_duplicates(subset=["Date"], keep="first")
        data = data.sort_values("Date")

    # 2. Mã hóa Has_AC (Yes/No -> 1/0)
    if "Has_AC" in data.columns:
        ac_map = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}
        mapped = data["Has_AC"].astype(str).str.strip().str.lower().map(ac_map)
        data["Has_AC"] = mapped.fillna(0).astype(int)

    # 3. Ép kiểu số & lọc giá trị âm bất thường cho các cột đo lường
    num_cols = [
        "Energy_Consumption_kWh",
        "Household_Size",
        "Avg_Temperature_C",
        "Peak_Hours_Usage_kWh",
    ]
    for col in num_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
            if col != "Avg_Temperature_C":
                data.loc[data[col] < 0, col] = pd.NA

    # Nội suy nếu có giá trị thiếu phát sinh sau bước ép kiểu/lọc
    existing_num = [c for c in num_cols if c in data.columns]
    if existing_num:
        if "Household_ID" in data.columns:
            data[existing_num] = data.groupby("Household_ID")[existing_num].transform(
                lambda s: s.interpolate(method="linear", limit_direction="both").ffill().bfill()
            )
        else:
            data[existing_num] = (
                data[existing_num].interpolate(method="linear", limit_direction="both").ffill().bfill()
            )
        data = data.dropna(subset=existing_num, how="all")

    if "Household_Size" in data.columns:
    # Chỉ chấp nhận số nguyên dương
        valid_size = (
        data["Household_Size"].notna()
        & (data["Household_Size"] > 0)
        & (data["Household_Size"] % 1 == 0)
    )

    data.loc[~valid_size, "Household_Size"] = pd.NA
    data["Household_Size"] = data["Household_Size"].astype("Int64")

    # 4. Tạo đặc trưng lịch & tỷ lệ giờ cao điểm
    if "Date" in data.columns:
        data["day_of_week"] = data["Date"].dt.day_of_week
        data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
        data["month"] = data["Date"].dt.month

    if {"Peak_Hours_Usage_kWh", "Energy_Consumption_kWh"}.issubset(data.columns):
        safe_total = data["Energy_Consumption_kWh"].replace(0, pd.NA)
        data["peak_ratio"] = (data["Peak_Hours_Usage_kWh"] / safe_total).fillna(0.0)

    return data.reset_index(drop=True)


def main(scale_method: str = "minmax") -> None:
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    out_csv = root / "data" / "processed" / "clean_data.csv"
    dl_csv = root / "data" / "processed" / "dl_normalized.csv"

    raw_df = load_raw_csv(raw_dir)
    clean_df = process_electricity_data(raw_df)
    dl_df = normalize_for_dl(
        clean_df,
        cols=("Energy_Consumption_kWh", "Peak_Hours_Usage_kWh"),
        method=scale_method,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_csv, index=False)
    dl_df.to_csv(dl_csv, index=False)

    print("=" * 60)
    print("ĐÃ XỬ LÝ XONG DỮ LIỆU")
    print("=" * 60)
    print("Kích thước clean_df:", clean_df.shape)
    print("Cột:", clean_df.columns.tolist())
    print("Giá trị thiếu còn lại:\n", clean_df.isna().sum())
    print("\nclean_df shape:", clean_df.shape, "-> lưu tại:", out_csv)
    print("5 dòng đầu:\n", clean_df.head(5))

    print("=" * 60)
    print("\ndl_df shape   :", dl_df.shape, "-> lưu tại:", dl_csv)
    print("5 dòng đầu cột chuẩn hóa:")
    suffix = "_minmax" if scale_method == "minmax" else "_std"
    print(
        dl_df[
            [
                "Energy_Consumption_kWh",
                f"Energy_Consumption_kWh{suffix}",
                "Peak_Hours_Usage_kWh",
                f"Peak_Hours_Usage_kWh{suffix}",
            ]
        ].head(5)
    )

if __name__ == "__main__":
    main(scale_method="minmax")