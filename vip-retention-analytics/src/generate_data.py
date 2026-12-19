"""
Generate a synthetic dataset for a FICTIONAL premium subscription business ("Lumi+").

Every customer, manager and number here is made up. The data is shaped to look
realistic (seasonality, churn, reactivation, QA effects) so the analysis has a story.

Run:  python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 400
MONTHS = pd.period_range("2025-01", "2025-12", freq="M")
OUT = Path(__file__).resolve().parents[1] / "data"

rng = np.random.default_rng(SEED)

MANAGERS = {
    "M01": "Aria Sen", "M02": "Kabir Rao", "M03": "Meera Das", "M04": "Rohan Iyer",
    "M05": "Tara Bose", "M06": "Vikram Nair", "M07": "Zoya Khan", "M08": "Ishaan Roy",
}
# Each manager has a "quality" level that drives QA score and retention
MANAGER_QUALITY = {"M01": 0.92, "M02": 0.78, "M03": 0.88, "M04": 0.70,
                   "M05": 0.95, "M06": 0.82, "M07": 0.75, "M08": 0.86}

TIERS = ["Gold", "Platinum", "Diamond"]
TIER_P = [0.55, 0.32, 0.13]
TIER_SPEND = {"Gold": 180, "Platinum": 520, "Diamond": 1650}   # avg monthly revenue (USD)
CHANNELS = ["Organic", "Referral", "Paid Social", "Partner"]


def make_customers() -> pd.DataFrame:
    tier = rng.choice(TIERS, N_CUSTOMERS, p=TIER_P)
    mgr = rng.choice(list(MANAGERS), N_CUSTOMERS)
    signup = rng.choice(pd.period_range("2023-01", "2024-12", freq="M").astype(str), N_CUSTOMERS)
    return pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(1, N_CUSTOMERS + 1)],
        "tier": tier,
        "account_manager_id": mgr,
        "signup_month": signup,
        "acquisition_channel": rng.choice(CHANNELS, N_CUSTOMERS, p=[0.35, 0.3, 0.2, 0.15]),
    })


def make_activity(customers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    season = {1: 1.00, 2: 0.96, 3: 1.02, 4: 1.00, 5: 0.98, 6: 0.94,
              7: 0.90, 8: 0.92, 9: 1.00, 10: 1.05, 11: 1.10, 12: 1.15}
    for c in customers.itertuples():
        active = True
        base = TIER_SPEND[c.tier] * rng.lognormal(0, 0.35)
        q = MANAGER_QUALITY[c.account_manager_id]
        for m in MONTHS:
            # monthly churn risk: lower for better managers
            churn_p = 0.035 + (1 - q) * 0.10
            # story: Diamond clients of M04 had a service gap in Jun-Aug
            if c.tier == "Diamond" and c.account_manager_id == "M04" and m.month in (6, 7, 8):
                churn_p += 0.20
            if active and rng.random() < churn_p:
                active = False
            elif not active and rng.random() < 0.06:          # organic comeback
                active = True
            if active:
                rev = base * season[m.month] * rng.normal(1, 0.15)
                sessions = max(1, int(rng.normal(14 if c.tier == "Gold" else 20, 5)))
                touches = int(rng.poisson(2 + 3 * q))
            else:
                rev, sessions, touches = 0.0, 0, int(rng.poisson(0.5))
            rows.append((c.customer_id, str(m), int(active), round(max(rev, 0), 2), sessions, touches))
    return pd.DataFrame(rows, columns=["customer_id", "month", "active", "revenue_usd",
                                       "sessions", "manager_touches"])


def make_campaigns(activity: pd.DataFrame) -> pd.DataFrame:
    """Reactivation campaigns sent to customers inactive in a given month."""
    lapsed = activity[activity.active == 0].sample(frac=0.6, random_state=SEED)
    types = rng.choice(["Personal call", "Personalised offer", "Email"], len(lapsed), p=[0.3, 0.3, 0.4])
    win_p = {"Personal call": 0.24, "Personalised offer": 0.17, "Email": 0.06}
    cost = {"Personal call": 12.0, "Personalised offer": 35.0, "Email": 0.5}
    out = pd.DataFrame({
        "customer_id": lapsed.customer_id.values,
        "month": lapsed.month.values,
        "campaign_type": types,
    })
    out["reactivated"] = [int(rng.random() < win_p[t]) for t in types]
    out["cost_usd"] = [cost[t] for t in types]
    return out.sort_values(["month", "customer_id"]).reset_index(drop=True)


def make_qa() -> pd.DataFrame:
    rows = []
    for mid, q in MANAGER_QUALITY.items():
        for m in MONTHS:
            calls = int(rng.integers(18, 40))
            score = np.clip(rng.normal(q * 100, 3.5), 55, 100)
            if mid == "M04" and m.month in (6, 7, 8):
                score -= 9
            violations = int(rng.poisson(max(0.2, (100 - score) / 8)))
            rows.append((mid, MANAGERS[mid], str(m), calls, round(score, 1), violations))
    return pd.DataFrame(rows, columns=["account_manager_id", "manager_name", "month",
                                       "calls_reviewed", "avg_qa_score", "violations"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    customers = make_customers()
    activity = make_activity(customers)
    campaigns = make_campaigns(activity)
    qa = make_qa()
    customers.to_csv(OUT / "customers.csv", index=False)
    activity.to_csv(OUT / "monthly_activity.csv", index=False)
    campaigns.to_csv(OUT / "reactivation_campaigns.csv", index=False)
    qa.to_csv(OUT / "qa_scores.csv", index=False)
    print(f"customers={len(customers)} activity={len(activity)} "
          f"campaigns={len(campaigns)} qa={len(qa)}")


if __name__ == "__main__":
    main()
