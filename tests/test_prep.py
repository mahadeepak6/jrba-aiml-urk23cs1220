from pathlib import Path

import pandas as pd
from pandas.api.types import is_integer_dtype
from pandas.testing import assert_frame_equal

import prep


_COLUMNS = [
    "customer_id",
    "area",
    "area_type",
    "plan",
    "monthly_fee",
    "tenure_months",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
    "payment_mode",
    "final_bill_raised",
    "churned",
]


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 2.
def _row(
    customer_id,
    *,
    area=" Area ",
    area_type=" urban ",
    plan=" plus ",
    monthly_fee="Rs 1,299",
    tenure="2.0",
    speed="",
    outages=" 2 ",
    calls=" 3 ",
    late_payments=" 1 ",
    payment=" UPI ",
    final_bill=" No ",
    churn=" yes ",
):
    return [
        customer_id,
        area,
        area_type,
        plan,
        monthly_fee,
        tenure,
        speed,
        outages,
        calls,
        late_payments,
        payment,
        final_bill,
        churn,
    ]


def test_load_raw_preserves_text_and_empty_cells(tmp_path):
    path = tmp_path / "small.csv"
    path.write_text("customer_id,value\n0007,\n", encoding="utf-8")

    raw = prep.load_raw(path)

    assert raw.loc[0, "customer_id"] == "0007"
    assert raw.loc[0, "value"] == ""
    assert raw.isna().sum().sum() == 0


def test_clean_customers_applies_rules_and_preserves_input():
    raw = pd.DataFrame(
        [
            _row(" A "),
            _row("A", plan="basic", monthly_fee="499", churn="No"),
            _row("B", churn="unknown"),
            _row("C", tenure="0"),
            _row("D", tenure="-1"),
            _row("E", tenure="1.5"),
            _row("F", tenure=""),
            _row(
                "G",
                area_type=" rural ",
                plan=" BASIC ",
                monthly_fee="499",
                tenure="3",
                speed="12.5",
                churn=" No ",
            ),
        ],
        columns=_COLUMNS,
    )
    original = raw.copy(deep=True)

    clean = prep.clean_customers(raw)

    assert_frame_equal(raw, original)
    assert list(clean.columns) == _COLUMNS
    assert clean.index.equals(pd.RangeIndex(2))
    assert clean["customer_id"].tolist() == ["A", "G"]
    assert clean.loc[0, "area"] == "Area"
    assert clean.loc[0, "plan"] == "Plus"
    assert clean.loc[0, "area_type"] == "Urban"
    assert clean.loc[0, "monthly_fee"] == 1299
    assert clean.loc[0, "payment_mode"] == "UPI"
    assert clean.loc[0, "final_bill_raised"] == "No"
    assert clean.loc[0, "churned"] == 1
    assert clean.loc[1, "churned"] == 0
    assert clean.loc[0, "tenure_months"] == 2
    assert pd.isna(clean.loc[0, "avg_speed_mbps"])
    assert clean.loc[1, "avg_speed_mbps"] == 12.5
    assert all(
        is_integer_dtype(clean[column].dtype)
        for column in [
            "monthly_fee",
            "tenure_months",
            "outages_last_3m",
            "support_calls_last_3m",
            "late_payments_last_6m",
            "churned",
        ]
    )


def test_clean_customers_matches_dataset_reference_values():
    dataset = Path(__file__).resolve().parents[1] / "data" / "customers.csv"
    raw = prep.load_raw(dataset)
    original = raw.copy(deep=True)

    clean = prep.clean_customers(raw)

    assert_frame_equal(raw, original)
    assert len(raw) == 621
    assert len(clean) == 600
    assert clean["churned"].sum() == 158
    assert clean["avg_speed_mbps"].isna().sum() == 31
    assert clean.iloc[0]["customer_id"] == "MFN1001"
    assert clean.iloc[-1]["customer_id"] == "MFN1609"

    assert prep.churn_rate_by(clean, "payment_mode").to_dict() == {
        "AutoPay": 15.9,
        "Cash": 37.9,
        "UPI": 23.8,
    }
    assert prep.churn_rate_by(clean, "support_calls_last_3m").to_dict() == {
        0: 17.5,
        1: 20.5,
        2: 32.4,
        3: 33.9,
        4: 58.6,
        5: 71.4,
        6: 66.7,
    }
    assert prep.churn_rate_by(clean, "area_type").to_dict() == {
        "Rural": 27.8,
        "Urban": 25.2,
    }
    assert clean.groupby("plan")["monthly_fee"].mean().round(1).to_dict() == {
        "Basic": 487.5,
        "Plus": 688.8,
        "Pro": 991.2,
    }


def test_churn_rate_by_sorts_text_and_numeric_groups():
    text_groups = pd.DataFrame(
        {
            "group": ["b", "a", "b", "a", "c"],
            "churned": [1, 0, 0, 1, 1],
        }
    )
    numeric_groups = pd.DataFrame(
        {"group": [10, 2, 10], "churned": [1, 0, 0]}
    )

    assert prep.churn_rate_by(text_groups, "group").to_dict() == {
        "a": 50.0,
        "b": 50.0,
        "c": 100.0,
    }
    assert prep.churn_rate_by(numeric_groups, "group").to_dict() == {
        2: 0.0,
        10: 50.0,
    }


def test_main_prints_metrics_and_writes_all_outputs(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "customers.csv"
    pd.DataFrame(
        [
            _row("X", tenure="2", speed="", churn="Yes"),
            _row("Y", tenure="1", speed="5", churn="No"),
        ],
        columns=_COLUMNS,
    ).to_csv(dataset, index=False)
    monkeypatch.chdir(tmp_path)

    assert prep.main([str(dataset)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "Raw rows: 2",
        "Clean rows: 2",
        "Churn rate: 50.0%",
        "Missing avg_speed_mbps: 1",
    ]
    output = tmp_path / "out"
    clean = pd.read_csv(output / "customers_clean.csv")
    assert len(clean) == 2
    for chart in ("eda.png", "churn_by_area_type.png"):
        image = (output / chart).read_bytes()
        assert image.startswith(b"\x89PNG\r\n\x1a\n")
