from pathlib import Path
import pandas as pd


def locate_raw_csv(raw_dir: Path) -> Path:
    """Tìm file .csv đầu tiên trong thư mục dữ liệu thô."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Thư mục '{raw_dir}' không tồn tại.")

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Không tìm thấy file .csv nào trong '{raw_dir}'. "
            "Hãy copy file .csv vào data/raw/."
        )

    if len(csv_files) > 1:
        print(f"Tìm thấy {len(csv_files)} file .csv -> chọn file đầu tiên: {csv_files[0].name}")
    else:
        print(f"Đã tìm thấy file raw: {csv_files[0].name}")

    return csv_files[0]


def load_raw_csv(csv_path: Path) -> pd.DataFrame:
    """Đọc file .csv thô và tự nhận diện dấu phân cách."""
    print(f"Đang đọc file: {csv_path} ...")
    df = pd.read_csv(csv_path, sep=None, engine="python")
    print("Đọc file thành công.")
    return df


def show_raw_summary(df: pd.DataFrame) -> None:
    """In thông tin sơ bộ để kiểm tra cấu trúc dữ liệu trước khi làm sạch."""
    print("=" * 60)
    print(f"Kích thước (số dòng, số cột): {df.shape}")
    print(f"Danh sách cột ({len(df.columns)}): {df.columns.tolist()}")

    print("\n--- Kiểu dữ liệu ---")
    print(df.dtypes)

    print("\n--- Số giá trị thiếu (NaN) ---")
    print(df.isna().sum())

    print("\n--- 5 dòng đầu ---")
    print(df.head(5))

    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        print("\n--- Thống kê nhanh các cột số ---")
        print(num_df.describe().T[["count", "mean", "min", "max"]])


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"

    raw_file = locate_raw_csv(raw_dir)
    raw_df = load_raw_csv(raw_file)
    show_raw_summary(raw_df)