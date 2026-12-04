import hashlib
import json
import os
import random
import re

import pandas as pd

from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
from schema_check import SCHEMA, validate_record


os.makedirs("data/clean", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d",
    "autopay", "signup_date", "cancellation_reason",
    "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch",
    "signup_date_invalid"
]

TICKET_COLUMNS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel",
    "priority", "city", "agent_id", "resolution_hours", "text"
]

MISSING = {"", "NA", "null", "None"}


def is_missing(value):
    return str(value).strip() in MISSING


def read_raw():
    return pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )


def audit_subscribers(raw, plans):
    df = raw.copy()
    plan_ids = set(plans["plan_id"].astype(str))

    missing = {
        col: df[col].map(is_missing)
        for col in df.columns
    }

    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    billed = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    eligible = tenure.between(1, 72) & (charges > 0)
    mismatch = eligible & (billed != tenure * charges)

    signup = pd.to_datetime(df["signup_date"], errors="coerce")

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", int(df.duplicated().sum())),
        (
            "key_duplicate_rows_after_exact",
            int(df.drop_duplicates().duplicated(
                subset=["subscriber_id"], keep="first"
            ).sum())
        ),
        ("missing_tenure_months", int(missing["tenure_months"].sum())),
        ("missing_monthly_charges_inr", int(missing["monthly_charges_inr"].sum())),
        ("missing_support_calls_30d", int(missing["support_calls_30d"].sum())),
        ("missing_plan_id", int(missing["plan_id"].sum())),
        ("contract_distinct_raw", df["contract"].nunique(dropna=False)),
        ("city_distinct_raw", df["city"].nunique(dropna=False)),
        (
            "tenure_out_of_range",
            int((tenure.notna() & ~tenure.between(1, 72)).sum())
        ),
        (
            "monthly_charges_not_positive",
            int((charges.notna() & (charges <= 0)).sum())
        ),
        ("billing_total_mismatch", int(mismatch.sum())),
        ("unparseable_signup_date", int(signup.isna().sum())),
        (
            "unknown_plan_id",
            int((~missing["plan_id"] & ~df["plan_id"].isin(plan_ids)).sum())
        )
    ]

    pd.DataFrame(checks, columns=["check", "value"]).to_csv(
        "outputs/audit_report.csv", index=False
    )


def make_validation_report(raw, clean):
    records = []

    for stage, frame in [("raw", raw), ("clean", clean)]:
        counts = {}
        rows_with_violation = 0

        for record in frame.to_dict(orient="records"):
            violations = validate_record(record, SCHEMA)

            if violations:
                rows_with_violation += 1

            for field, rule in violations:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1

        for (field, rule), count in sorted(counts.items()):
            records.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": count
            })

        records.append({
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_violation
        })

    pd.DataFrame(
        records, columns=["stage", "field", "rule", "violations"]
    ).to_csv("outputs/validation_report.csv", index=False)


def clean_subscribers(raw, valid_plans):
    df = raw.copy()

    # 1. Trim columns and collapse repeated inner spaces.
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].str.replace(r"\s+", " ", regex=True)

    # 2. Convert placeholders to missing, except cancellation_reason.
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace(list(MISSING), pd.NA)

    # 3. Standardise text fields.
    df["name"] = df["name"].fillna("").str.title()
    df["phone"] = df["phone"].fillna("").str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (
        df["contract"].fillna("").str.lower().str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].fillna("").str.title()

    # 4. Drop exact duplicate rows.
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact - len(df)

    # 5. Keep latest row per subscriber; later file row wins on a tie.
    df["_file_order"] = range(len(df))
    df["_updated_sort"] = pd.to_datetime(df["last_updated"], errors="coerce")
    before_key = len(df)

    df = df.sort_values(
        ["_updated_sort", "_file_order"],
        kind="mergesort"
    ).drop_duplicates("subscriber_id", keep="last").copy()

    stale_dropped = before_key - len(df)

    # 6. Reject missing or unknown plans.
    rejected = []
    valid_plan_set = set(valid_plans)

    for _, row in df.iterrows():
        if pd.isna(row["plan_id"]):
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "missing_plan_id"
            })
        elif row["plan_id"] not in valid_plan_set:
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "unknown_plan_id"
            })

    df = df[df["plan_id"].isin(valid_plan_set)].copy()

    # 7. Convert numeric columns and mark missing/invalid values.
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = pd.NA
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = pd.NA

    # Also flag values made missing by the validity rules.
    df["tenure_months_imputed"] |= df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] |= df["monthly_charges_inr"].isna()

    # 8. Impute using medians.
    tenure_median = df["tenure_months"].median()
    support_median = df["support_calls_30d"].median()

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)

    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].median()
    global_charge_median = df["monthly_charges_inr"].median()

    df["monthly_charges_inr"] = df.apply(
        lambda row: (
            plan_medians.get(row["plan_id"], global_charge_median)
            if pd.isna(row["monthly_charges_inr"])
            else row["monthly_charges_inr"]
        ),
        axis=1
    )

    # 9. Parse signup date.
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # 10. Billing mismatch only when neither input was imputed.
    billed = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    expected_billed = df["tenure_months"] * df["monthly_charges_inr"]

    eligible = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
    )
    df["billing_mismatch"] = eligible & (billed != expected_billed)

    # 11. Integer columns.
    for col in ["tenure_months", "support_calls_30d",
                "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(int)

    df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(float)

    # 12. Sort and select the exact required output columns.
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    df = df[SUBSCRIBER_COLUMNS]

    counts = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df)
    }

    return df, rejected, counts


def run_imputation_experiment(clean, raw):
    # Identify subscribers whose original charge was present and positive.
    raw_valid = raw.copy()
    raw_valid["monthly_charges_inr"] = pd.to_numeric(
        raw_valid["monthly_charges_inr"], errors="coerce"
    )
    raw_valid = raw_valid[
        raw_valid["monthly_charges_inr"].notna()
        & (raw_valid["monthly_charges_inr"] > 0)
    ]

    valid_ids = set(raw_valid["subscriber_id"])
    sample = clean[clean["subscriber_id"].isin(valid_ids)].sort_values(
        "subscriber_id"
    ).copy()

    actual = sample["monthly_charges_inr"].astype(float).to_numpy()
    n = len(sample)

    rng = random.Random(7)
    hidden_indices = rng.sample(range(n), 200)
    hidden_set = set(hidden_indices)

    remaining = [i for i in range(n) if i not in hidden_set]
    remaining_values = actual[remaining]

    global_mean = float(remaining_values.mean())
    global_median = float(pd.Series(remaining_values).median())

    plan_values = sample["plan_id"].to_numpy()
    plan_medians = {}

    for plan in set(plan_values):
        values = [
            actual[i] for i in remaining
            if plan_values[i] == plan
        ]
        plan_medians[plan] = (
            float(pd.Series(values).median())
            if values else global_median
        )

    errors = {
        "global_mean": [],
        "global_median": [],
        "plan_median": []
    }

    for i in hidden_indices:
        errors["global_mean"].append(abs(actual[i] - global_mean))
        errors["global_median"].append(abs(actual[i] - global_median))
        errors["plan_median"].append(
            abs(actual[i] - plan_medians[plan_values[i]])
        )

    result = [
        {"strategy": strategy, "mae_inr": round(sum(values) / len(values), 2)}
        for strategy, values in errors.items()
    ]

    pd.DataFrame(result).to_csv(
        "outputs/imputation_experiment.csv", index=False
    )


def clean_other_sources(subscribers):
    subscriber_ids = set(subscribers["subscriber_id"])

    # Fetch and deduplicate tickets using the ingestion function.
    api = MockTicketAPI()
    tickets, _ = fetch_all(api, per_page=50, sleep=lambda s: None)

    rejected = []

    kept_tickets = []
    for ticket in tickets:
        if ticket["subscriber_id"] not in subscriber_ids:
            rejected.append({
                "entity": "ticket",
                "record_id": ticket["ticket_id"],
                "reason": "orphan_subscriber"
            })
        else:
            kept_tickets.append(ticket)

    ticket_df = pd.DataFrame(kept_tickets, columns=TICKET_COLUMNS)
    ticket_df["created_at"] = pd.to_datetime(
        ticket_df["created_at"], errors="coerce"
    ).dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    ticket_df["resolution_hours"] = ticket_df["resolution_hours"].fillna("")
    ticket_df = ticket_df.sort_values("ticket_id").reset_index(drop=True)
    ticket_df.to_csv("data/clean/tickets.csv", index=False)

    # Remove monthly usage for subscribers not in the clean table.
    usage = pd.read_csv(
        "data/monthly_usage.csv", dtype=str, keep_default_na=False
    )

    orphan_usage = usage[~usage["subscriber_id"].isin(subscriber_ids)]

    for _, row in orphan_usage.iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": row["subscriber_id"] + "|" + row["month"],
            "reason": "orphan_subscriber"
        })

    usage = usage[usage["subscriber_id"].isin(subscriber_ids)].copy()
    usage = usage.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    return rejected, len(ticket_df), len(usage)


def main():
    raw = read_raw()
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)

    # Audit the untouched raw export.
    audit_subscribers(raw, plans)

    # Validate raw records.
    make_validation_report(raw, pd.DataFrame())

    # First complete cleaning run.
    clean1, rejected1, counts1 = clean_subscribers(
        raw, plans["plan_id"].tolist()
    )
    clean1.to_csv("data/clean/subscribers.csv", index=False)

    # Second independent full subscriber-cleaning run for SHA-256 check.
    clean2, rejected2, counts2 = clean_subscribers(
        raw, plans["plan_id"].tolist()
    )
    clean2.to_csv("data/clean/subscribers.csv", index=False)

    with open("data/clean/subscribers.csv", "rb") as f:
        sha256_run2 = hashlib.sha256(f.read()).hexdigest()

    # Hash the first run by writing it once more and reading its bytes.
    clean1.to_csv("data/clean/subscribers.csv", index=False)
    with open("data/clean/subscribers.csv", "rb") as f:
        sha256_run1 = hashlib.sha256(f.read()).hexdigest()

    # Restore the second-run output (it should be byte-identical).
    clean2.to_csv("data/clean/subscribers.csv", index=False)

    # Validate cleaned records as strings.
    clean_for_validation = pd.read_csv(
        "data/clean/subscribers.csv", dtype=str, keep_default_na=False
    )

    # Rebuild the validation report with both stages.
    validation_rows = []
    for stage, frame in [("raw", raw), ("clean", clean_for_validation)]:
        counts = {}
        rows_with_violation = 0

        for record in frame.to_dict(orient="records"):
            violations = validate_record(record, SCHEMA)
            if violations:
                rows_with_violation += 1
            for field, rule in violations:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1

        for (field, rule), value in sorted(counts.items()):
            validation_rows.append([stage, field, rule, value])

        validation_rows.append([
            stage, "ALL", "rows_with_any_violation", rows_with_violation
        ])

    pd.DataFrame(
        validation_rows,
        columns=["stage", "field", "rule", "violations"]
    ).to_csv("outputs/validation_report.csv", index=False)

    # Run the imputation experiment.
    run_imputation_experiment(clean2, raw)

    # Clean tickets and usage.
    rejected_other, tickets_out, usage_out = clean_other_sources(clean2)

    all_rejected = rejected2 + rejected_other
    pd.DataFrame(
        all_rejected, columns=["entity", "record_id", "reason"]
    ).to_csv("outputs/rejected_rows.csv", index=False)

    log = {
        **counts2,
        "tickets_out": tickets_out,
        "usage_rows_out": usage_out,
        "rejected_tickets": sum(
            r["entity"] == "ticket" for r in rejected_other
        ),
        "rejected_usage_rows": sum(
            r["entity"] == "monthly_usage" for r in rejected_other
        ),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2
    }

    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    print("Part A cleaning completed.")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
