import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ---------------------------------------------------------------------------
# Step 1: Explore / generate synthetic payments with seeded fraud patterns
# ---------------------------------------------------------------------------
def generate_synthetic_payments(n_normal: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vendors = [f"V{i:03d}" for i in range(1, 21)]
    rows = []

    for i in range(n_normal):
        rows.append({
            "tx_id": f"TX{i+1:04d}",
            "vendor_id": str(rng.choice(vendors)),
            "amount": round(float(rng.lognormal(mean=7.2, sigma=0.6)), 2),
            "hour": int(rng.integers(8, 19)),
            "is_duplicate": 0,
            "bank_changed_recently": 0,
            "days_since_last_tx": int(rng.integers(5, 45)),
            "is_fraud": 0,
            "fraud_type": "normal",
        })

    # 15 seeded fraud rows across 3 patterns
    fraud_rows = [
        # Duplicate invoices (5)
        {"vendor_id": "V003", "amount": 4850.00, "hour": 10, "is_duplicate": 1, "bank_changed_recently": 0, "days_since_last_tx": 0, "fraud_type": "duplicate"},
        {"vendor_id": "V007", "amount": 3290.50, "hour": 11, "is_duplicate": 1, "bank_changed_recently": 0, "days_since_last_tx": 0, "fraud_type": "duplicate"},
        {"vendor_id": "V012", "amount": 7120.00, "hour": 14, "is_duplicate": 1, "bank_changed_recently": 0, "days_since_last_tx": 1, "fraud_type": "duplicate"},
        {"vendor_id": "V005", "amount": 2640.75, "hour": 9,  "is_duplicate": 1, "bank_changed_recently": 0, "days_since_last_tx": 0, "fraud_type": "duplicate"},
        {"vendor_id": "V018", "amount": 5510.25, "hour": 16, "is_duplicate": 1, "bank_changed_recently": 0, "days_since_last_tx": 0, "fraud_type": "duplicate"},
        # Recent bank account change + high/round amount (5)
        {"vendor_id": "V002", "amount": 15000.00, "hour": 22, "is_duplicate": 0, "bank_changed_recently": 1, "days_since_last_tx": 2, "fraud_type": "bank_change"},
        {"vendor_id": "V009", "amount": 20000.00, "hour": 23, "is_duplicate": 0, "bank_changed_recently": 1, "days_since_last_tx": 1, "fraud_type": "bank_change"},
        {"vendor_id": "V014", "amount": 12000.00, "hour": 3,  "is_duplicate": 0, "bank_changed_recently": 1, "days_since_last_tx": 3, "fraud_type": "bank_change"},
        {"vendor_id": "V019", "amount": 9500.00,  "hour": 2,  "is_duplicate": 0, "bank_changed_recently": 1, "days_since_last_tx": 2, "fraud_type": "bank_change"},
        {"vendor_id": "V006", "amount": 18000.00, "hour": 21, "is_duplicate": 0, "bank_changed_recently": 1, "days_since_last_tx": 1, "fraud_type": "bank_change"},
        # Round-amount off-hours anomalies (5)
        {"vendor_id": "V011", "amount": 25000.00, "hour": 1,  "is_duplicate": 0, "bank_changed_recently": 0, "days_since_last_tx": 1, "fraud_type": "round_amount_anomaly"},
        {"vendor_id": "V015", "amount": 30000.00, "hour": 4,  "is_duplicate": 0, "bank_changed_recently": 0, "days_since_last_tx": 0, "fraud_type": "round_amount_anomaly"},
        {"vendor_id": "V004", "amount": 10000.00, "hour": 23, "is_duplicate": 0, "bank_changed_recently": 0, "days_since_last_tx": 1, "fraud_type": "round_amount_anomaly"},
        {"vendor_id": "V017", "amount": 40000.00, "hour": 2,  "is_duplicate": 0, "bank_changed_recently": 0, "days_since_last_tx": 0, "fraud_type": "round_amount_anomaly"},
        {"vendor_id": "V020", "amount": 22000.00, "hour": 3,  "is_duplicate": 0, "bank_changed_recently": 0, "days_since_last_tx": 1, "fraud_type": "round_amount_anomaly"},
    ]

    for idx, f in enumerate(fraud_rows, start=n_normal + 1):
        rows.append({"tx_id": f"TX{idx:04d}", "is_fraud": 1, **f})

    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 2: Deterministic Rules (explainable signals)
# ---------------------------------------------------------------------------
def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rule_scores, rule_reasons = [], []

    for _, row in df.iterrows():
        score = 0.0
        reasons = []

        if row["is_duplicate"] == 1:
            score += 0.45
            reasons.append("duplicate invoice")
        if row["bank_changed_recently"] == 1:
            score += 0.45
            reasons.append("recent bank account change")
        if row["amount"] >= 5000 and row["amount"] % 500 == 0:
            score += 0.25
            reasons.append(f"round amount ({row['amount']:,.0f})")
        if row["hour"] < 6 or row["hour"] >= 21:
            score += 0.20
            reasons.append(f"off-hours ({row['hour']:02d}:00)")

        rule_scores.append(min(score, 1.0))
        rule_reasons.append(reasons)

    df["rule_score"] = rule_scores
    df["rule_reasons"] = rule_reasons
    return df


# ---------------------------------------------------------------------------
# Step 3: Isolation Forest (unsupervised ML anomaly detection)
# ---------------------------------------------------------------------------
def run_isolation_forest(df: pd.DataFrame, contamination: float = 0.06) -> pd.DataFrame:
    df = df.copy()
    features = ["amount", "hour", "is_duplicate", "bank_changed_recently", "days_since_last_tx"]

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    model.fit(df[features])

    raw = model.decision_function(df[features])
    iso_norm = (raw.max() - raw) / (raw.max() - raw.min() + 1e-9)

    df["ml_score"] = iso_norm
    df["ml_flag"] = (model.predict(df[features]) == -1).astype(int)
    return df


# ---------------------------------------------------------------------------
# Step 4 & 5: Combine scores, explain Top 10, compute precision@10
# ---------------------------------------------------------------------------
def build_reason(row: pd.Series) -> str:
    parts = list(row["rule_reasons"])
    if row["ml_score"] >= 0.70:
        parts.append(f"strong IsolationForest outlier (ml={row['ml_score']:.2f})")
    elif row["ml_score"] >= 0.45:
        parts.append(f"moderate anomaly score (ml={row['ml_score']:.2f})")
    return "; ".join(parts) if parts else f"unusual statistical profile (ml={row['ml_score']:.2f})"


def score_and_evaluate(df: pd.DataFrame, k: int = 10, rule_weight: float = 0.6) -> pd.DataFrame:
    df = df.copy()
    df["combined_score"] = (rule_weight * df["rule_score"]) + ((1.0 - rule_weight) * df["ml_score"])
    df["reason"] = df.apply(build_reason, axis=1)

    ranked = df.sort_values("combined_score", ascending=False).reset_index(drop=True)
    top_k = ranked.head(k)
    precision_at_k = top_k["is_fraud"].sum() / k

    print(f"\n=== TrustGuard: Top {k} Flagged Payments ===")
    for i, row in top_k.iterrows():
        label = "FRAUD" if row["is_fraud"] == 1 else "FALSE_POS"
        print(
            f"{i+1:2d}. {row['tx_id']} | {row['vendor_id']} | "
            f"${row['amount']:>9,.2f} | score={row['combined_score']:.3f} "
            f"(rule={row['rule_score']:.2f}, ml={row['ml_score']:.2f}) | "
            f"[{label}] -> {row['reason']}"
        )

    print(f"\nprecision@{k} = {precision_at_k:.2f} ({int(top_k['is_fraud'].sum())}/{k} true seeded fraud)")
    return ranked


if __name__ == "__main__":
    payments = generate_synthetic_payments()
    payments = apply_rules(payments)
    payments = run_isolation_forest(payments, contamination=0.06)
    scored_table = score_and_evaluate(payments, k=10, rule_weight=0.6)
    scored_table.drop(columns=["rule_reasons"]).to_csv("trustguard_scored.csv", index=False)
    print("Saved full scored table to trustguard_scored.csv")