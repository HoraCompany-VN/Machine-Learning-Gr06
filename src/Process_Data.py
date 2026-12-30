from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Thư mục chứa file lọc.py (d:\máy học)
BASE_DIR = Path(__file__).resolve().parent

# 1. ĐỌC DỮ LIỆU TRỰC TIẾP TỪ loan_approval_dataset.csv
csv_path = BASE_DIR / "loan_approval_dataset.csv"
df_raw = pd.read_csv(csv_path)

print("=== TRƯỚC KHI LỌC ===")
print(f"Kích thước: {df_raw.shape[0]} dòng x {df_raw.shape[1]} cột")
print(f"Số ô thiếu (missing): {df_raw.isna().sum().sum()}")
print(f"Số dòng trùng lặp: {df_raw.duplicated().sum()}")
print(f"Số dòng có residential_assets_value < 0: {(df_raw[' residential_assets_value'] < 0).sum()}")

# 2. LỌC & LÀM SẠCH DỮ LIỆU
df = df_raw.copy()

# 2.1. Xóa khoảng trắng thừa ở tên cột và dữ liệu chuỗi
df.columns = df.columns.str.strip()
str_cols = df.select_dtypes(include="object").columns
for col in str_cols:
    df[col] = df[col].str.strip()

# 2.2. Bỏ cột định danh không phục vụ phân tích / mô hình
df = df.drop(columns=["loan_id"])

# 2.3. Lọc bỏ các dòng có tài sản nhà ở âm (bất thường)
neg_count = (df["residential_assets_value"] < 0).sum()
df = df[df["residential_assets_value"] >= 0].copy()

# 2.4. Xóa dòng trùng (nếu có) và reset index
dup_after = df.duplicated().sum()
if dup_after > 0:
    df = df.drop_duplicates()
df = df.reset_index(drop=True)

print("\n=== SAU KHI LỌC ===")
print(f"Kích thước: {df.shape[0]} dòng x {df.shape[1]} cột")
print(f"Đã loại bỏ: {neg_count} dòng tài sản nhà ở âm, 1 cột loan_id, {dup_after} dòng trùng")
print("Phân bố loan_status:")
print(df["loan_status"].value_counts())
print((df["loan_status"].value_counts(normalize=True) * 100).round(2))

# Lưu dữ liệu đã lọc ngay trong thư mục d:\máy học
clean_csv_path = BASE_DIR / "loan_approval_cleaned.csv"
df.to_csv(clean_csv_path, index=False)

# 3. TRỰC QUAN HÓA PHÂN BỐ BẰNG MATPLOTLIB
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#f8f9fb"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.35
plt.rcParams["grid.linestyle"] = "--"

fig, axes = plt.subplots(3, 3, figsize=(16, 13))
fig.suptitle(
    f"Phân bố dữ liệu sau khi lọc — Loan Approval Dataset (n = {len(df):,} hồ sơ)",
    fontsize=16,
    fontweight="bold",
    y=0.98,
)

c_approved = "#2ca02c"
c_rejected = "#d62728"
c_blue = "#1f77b4"
c_orange = "#ff7f0e"
c_purple = "#9467bd"
c_teal = "#17becf"

# (1) Phân bố loan_status
ax = axes[0, 0]
counts = df["loan_status"].value_counts()
bars = ax.bar(counts.index, counts.values, color=[c_approved, c_rejected], width=0.55, edgecolor="white")
ax.set_title("1. Kết quả duyệt vay (loan_status)", fontweight="bold")
ax.set_ylabel("Số hồ sơ")
for bar, val in zip(bars, counts.values):
    pct = val / len(df) * 100
    ax.text(bar.get_x() + bar.get_width() / 2, val + 45, f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, max(counts.values) * 1.2)

# (2) Phân bố cibil_score theo loan_status
ax = axes[0, 1]
app_cibil = df.loc[df["loan_status"] == "Approved", "cibil_score"]
rej_cibil = df.loc[df["loan_status"] == "Rejected", "cibil_score"]
ax.hist(rej_cibil, bins=30, alpha=0.7, color=c_rejected, label="Rejected", edgecolor="white")
ax.hist(app_cibil, bins=30, alpha=0.7, color=c_approved, label="Approved", edgecolor="white")
ax.axvline(549, color="#111111", linestyle="--", linewidth=1.8, label="Ngưỡng 549")
ax.set_title("2. Điểm tín dụng (cibil_score) theo kết quả", fontweight="bold")
ax.set_xlabel("cibil_score (300 - 900)")
ax.set_ylabel("Số hồ sơ")
ax.legend(fontsize=9)

# (3) Tỷ lệ duyệt theo loan_term
ax = axes[0, 2]
term_ct = pd.crosstab(df["loan_term"], df["loan_status"], normalize="index") * 100
terms = term_ct.index.values
ax.bar(terms, term_ct["Approved"], width=1.4, color=c_approved, alpha=0.85, label="Approved")
ax.bar(terms, term_ct["Rejected"], width=1.4, bottom=term_ct["Approved"], color=c_rejected, alpha=0.85, label="Rejected")
ax.set_title("3. Tỷ lệ duyệt theo kỳ hạn (loan_term)", fontweight="bold")
ax.set_xlabel("Kỳ hạn vay (năm)")
ax.set_ylabel("Tỷ lệ (%)")
ax.set_xticks(terms)
ax.set_ylim(0, 108)
ax.legend(loc="upper right", fontsize=8)

# (4) Thu nhập hàng năm (income_annum)
ax = axes[1, 0]
ax.hist(df["income_annum"] / 1e6, bins=25, color=c_blue, alpha=0.85, edgecolor="white")
ax.set_title("4. Thu nhập hàng năm (income_annum)", fontweight="bold")
ax.set_xlabel("Triệu (đơn vị tiền tệ gốc)")
ax.set_ylabel("Số hồ sơ")

# (5) Số tiền vay (loan_amount)
ax = axes[1, 1]
ax.hist(df["loan_amount"] / 1e6, bins=25, color=c_orange, alpha=0.85, edgecolor="white")
ax.set_title("5. Số tiền xin vay (loan_amount)", fontweight="bold")
ax.set_xlabel("Triệu (đơn vị tiền tệ gốc)")
ax.set_ylabel("Số hồ sơ")

# (6) Số người phụ thuộc (no_of_dependents)
ax = axes[1, 2]
dep_counts = df["no_of_dependents"].value_counts().sort_index()
bars = ax.bar(dep_counts.index, dep_counts.values, color=c_teal, width=0.6, edgecolor="white")
ax.set_title("6. Số người phụ thuộc (no_of_dependents)", fontweight="bold")
ax.set_xlabel("Số người phụ thuộc")
ax.set_ylabel("Số hồ sơ")
ax.set_xticks(dep_counts.index)
for bar, val in zip(bars, dep_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val}", ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(0, max(dep_counts.values) * 1.15)

# (7) Học vấn (education)
ax = axes[2, 0]
edu_counts = df["education"].value_counts()
bars = ax.bar(edu_counts.index, edu_counts.values, color=[c_purple, "#c5b0d5"], width=0.55, edgecolor="white")
ax.set_title("7. Học vấn (education)", fontweight="bold")
ax.set_ylabel("Số hồ sơ")
for bar, val in zip(bars, edu_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 35, f"{val:,} ({val/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(0, max(edu_counts.values) * 1.18)

# (8) Tự kinh doanh (self_employed)
ax = axes[2, 1]
se_counts = df["self_employed"].value_counts()
bars = ax.bar(se_counts.index, se_counts.values, color=["#17becf", "#9edae5"], width=0.55, edgecolor="white")
ax.set_title("8. Tự kinh doanh (self_employed)", fontweight="bold")
ax.set_ylabel("Số hồ sơ")
for bar, val in zip(bars, se_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 35, f"{val:,} ({val/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(0, max(se_counts.values) * 1.18)

# (9) So sánh phân bố 4 loại tài sản (Boxplot)
ax = axes[2, 2]
asset_cols = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
asset_data = [df[c] / 1e6 for c in asset_cols]
bp = ax.boxplot(asset_data, tick_labels=["Nhà ở", "Thương mại", "Xa xỉ", "Ngân hàng"], patch_artist=True)
colors_bp = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]
for patch, color in zip(bp["boxes"], colors_bp):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.set_title("9. Phân bố giá trị tài sản (Boxplot)", fontweight="bold")
ax.set_ylabel("Triệu (đơn vị tiền tệ gốc)")

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
chart_path = BASE_DIR / "loan_approval_distributions.png"
fig.savefig(chart_path, dpi=150)

print(f"\nĐã lưu CSV đã lọc: {clean_csv_path}")
print(f"Đã lưu ảnh biểu đồ: {chart_path}")
plt.show()