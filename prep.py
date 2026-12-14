import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 1.
def load_raw(path):
    """Read CSV values as text and preserve empty fields as empty strings."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 1.
def clean_customers(raw):
    """Apply the eight required cleaning rules without changing raw."""
    cleaned = raw.copy(deep=True)

    for column in cleaned.columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    cleaned["plan"] = cleaned["plan"].str.title()
    cleaned["area_type"] = cleaned["area_type"].str.title()
    cleaned["monthly_fee"] = (
        cleaned["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(int)
    )

    churn = cleaned["churned"].str.lower().map({"yes": 1, "no": 0})
    valid_churn = churn.notna()
    cleaned = cleaned.loc[valid_churn].copy()
    cleaned["churned"] = churn.loc[valid_churn].astype(int)

    cleaned = cleaned.drop_duplicates(subset="customer_id", keep="first")

    tenure = pd.to_numeric(cleaned["tenure_months"], errors="coerce")
    valid_tenure = tenure.ge(1) & tenure.mod(1).eq(0)
    cleaned = cleaned.loc[valid_tenure].copy()
    cleaned["tenure_months"] = tenure.loc[valid_tenure].astype(int)

    cleaned["avg_speed_mbps"] = pd.to_numeric(
        cleaned["avg_speed_mbps"], errors="coerce"
    )
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m",
    ]
    for column in count_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="raise").astype(int)

    return cleaned.loc[:, raw.columns].reset_index(drop=True)


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 1.
def churn_rate_by(df, column):
    """Return one-decimal churn percentages sorted by group value."""
    return (
        df.groupby(column, sort=True)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 1.
def main(argv=None):
    """Clean customer data, save required charts, and print summary metrics."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default="data/customers.csv")
    args = parser.parse_args(argv)

    raw = load_raw(args.path)
    clean = clean_customers(raw)
    output_dir = Path("out")
    output_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_dir / "customers_clean.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, column, title in (
        (axes[0], "payment_mode", "Churn percentage by payment mode"),
        (
            axes[1],
            "support_calls_last_3m",
            "Churn percentage by support calls",
        ),
    ):
        churn_rate_by(clean, column).plot(kind="bar", ax=axis, color="steelblue")
        axis.set_title(title)
        axis.set_xlabel(column.replace("_", " ").title())
        axis.set_ylabel("Churn (%)")
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "eda.png", dpi=150)
    plt.close(fig)

    area_rates = churn_rate_by(clean, "area_type")
    area_fig, area_axis = plt.subplots(figsize=(6, 4))
    area_rates.plot(kind="bar", ax=area_axis, color="darkorange")
    area_axis.set_title("Churn percentage by area type")
    area_axis.set_xlabel("Area type")
    area_axis.set_ylabel("Churn (%)")
    area_axis.set_ylim(0, 100)
    area_axis.grid(axis="y", alpha=0.25)
    area_fig.tight_layout()
    area_fig.savefig(output_dir / "churn_by_area_type.png", dpi=150)
    plt.close(area_fig)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
