"""
VIP retention & reactivation analysis for the fictional "Lumi+" premium subscription business.

Reads the CSVs in data/, computes the KPIs, and writes:
  reports/kpi_summary.json   – every number used in the README and dashboard
  reports/kpi_summary.md     – a plain-text KPI report

Run:  python src/analysis.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data", ROOT / "reports"


def load():
    customers = pd.read_csv(DATA / "customers.csv")
    activity = pd.read_csv(DATA / "monthly_activity.csv")
    campaigns = pd.read_csv(DATA / "reactivation_campaigns.csv")
    qa = pd.read_csv(DATA / "qa_scores.csv")
    activity = activity.merge(customers, on="customer_id")
    return customers, activity, campaigns, qa


def monthly_kpis(activity: pd.DataFrame) -> pd.DataFrame:
    a = activity.sort_values(["customer_id", "month"]).copy()
    a["prev_active"] = a.groupby("customer_id")["active"].shift(1)
    g = a.groupby("month")
    out = pd.DataFrame({
        "active_customers": g["active"].sum(),
        "revenue_usd": g["revenue_usd"].sum().round(0),
    })
    prev = a[a.prev_active == 1].groupby("month")
    out["retention_rate"] = (prev["active"].mean() * 100).round(1)          # active last month -> still active
    lapsed = a[a.prev_active == 0].groupby("month")
    out["reactivation_rate"] = (lapsed["active"].mean() * 100).round(1)     # lapsed last month -> back
    out["arpu_usd"] = (out.revenue_usd / out.active_customers).round(0)
    return out.reset_index()


def tier_kpis(activity: pd.DataFrame) -> pd.DataFrame:
    g = activity.groupby("tier")
    h1 = activity[activity.month <= "2025-06"].groupby("tier")["revenue_usd"].sum()
    h2 = activity[activity.month > "2025-06"].groupby("tier")["revenue_usd"].sum()
    return pd.DataFrame({
        "customers": g["customer_id"].nunique(),
        "revenue_usd": g["revenue_usd"].sum().round(0),
        "share_of_revenue_pct": (g["revenue_usd"].sum() / activity.revenue_usd.sum() * 100).round(1),
        "active_rate_pct": (g["active"].mean() * 100).round(1),
        "h2_vs_h1_pct": ((h2 / h1 - 1) * 100).round(1),
    }).reindex(["Gold", "Platinum", "Diamond"]).reset_index()


def campaign_kpis(campaigns: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    avg_rev = activity.loc[activity.active == 1, "revenue_usd"].mean()
    g = campaigns.groupby("campaign_type")
    out = pd.DataFrame({
        "sent": g.size(),
        "reactivated": g["reactivated"].sum(),
        "win_rate_pct": (g["reactivated"].mean() * 100).round(1),
        "total_cost_usd": g["cost_usd"].sum().round(0),
    })
    out["cost_per_win_usd"] = (out.total_cost_usd / out.reactivated).round(1)
    out["est_month1_revenue_usd"] = (out.reactivated * avg_rev).round(0)
    out["roi_x"] = (out.est_month1_revenue_usd / out.total_cost_usd).round(1)
    return out.sort_values("win_rate_pct", ascending=False).reset_index()


def manager_kpis(activity: pd.DataFrame, qa: pd.DataFrame) -> pd.DataFrame:
    a = activity.sort_values(["customer_id", "month"]).copy()
    a["prev_active"] = a.groupby("customer_id")["active"].shift(1)
    ret = (a[a.prev_active == 1].groupby("account_manager_id")["active"].mean() * 100).round(1)
    rev = activity.groupby("account_manager_id")["revenue_usd"].sum().round(0)
    q = qa.groupby(["account_manager_id", "manager_name"]).agg(
        avg_qa_score=("avg_qa_score", "mean"), violations=("violations", "sum")).round(1)
    q = q.reset_index().set_index("account_manager_id")
    q["retention_rate_pct"] = ret
    q["revenue_usd"] = rev
    return q.reset_index().sort_values("avg_qa_score", ascending=False)


def diamond_m04_gap(activity: pd.DataFrame) -> dict:
    d = activity[(activity.tier == "Diamond") & (activity.account_manager_id == "M04")]
    before = d[d.month.isin(["2025-03", "2025-04", "2025-05"])]["revenue_usd"].sum()
    after = d[d.month.isin(["2025-06", "2025-07", "2025-08"])]["revenue_usd"].sum()
    return {"q_before_usd": round(before), "q_after_usd": round(after),
            "change_pct": round((after / before - 1) * 100, 1)}


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    customers, activity, campaigns, qa = load()
    monthly = monthly_kpis(activity)
    tiers = tier_kpis(activity)
    camp = campaign_kpis(campaigns, activity)
    mgrs = manager_kpis(activity, qa)
    gap = diamond_m04_gap(activity)
    corr = round(mgrs["avg_qa_score"].corr(mgrs["retention_rate_pct"]), 2)

    summary = {
        "headline": {
            "customers": int(len(customers)),
            "total_revenue_usd": round(activity.revenue_usd.sum()),
            "avg_monthly_retention_pct": round(monthly.retention_rate.mean(), 1),
            "avg_monthly_reactivation_pct": round(monthly.reactivation_rate.mean(), 1),
            "qa_retention_correlation": corr,
        },
        "monthly": monthly.to_dict(orient="records"),
        "tiers": tiers.to_dict(orient="records"),
        "campaigns": camp.to_dict(orient="records"),
        "managers": mgrs.to_dict(orient="records"),
        "diamond_m04_gap": gap,
    }
    (REPORTS / "kpi_summary.json").write_text(json.dumps(summary, indent=2))

    md = ["# KPI Summary – Lumi+ VIP Program (FY2025, synthetic data)\n",
          "## Headline\n", pd.Series(summary["headline"]).to_frame("value").to_markdown(), "\n",
          "## Monthly KPIs\n", monthly.to_markdown(index=False), "\n",
          "## Tier performance\n", tiers.to_markdown(index=False), "\n",
          "## Reactivation campaigns\n", camp.to_markdown(index=False), "\n",
          "## Account managers\n", mgrs.to_markdown(index=False), "\n",
          "## Diamond tier, manager M04: Q2 vs summer\n", pd.Series(gap).to_frame("value").to_markdown(), "\n"]
    (REPORTS / "kpi_summary.md").write_text("\n".join(md))
    print(json.dumps({k: summary[k] for k in ("headline", "diamond_m04_gap")}, indent=2))
    print(tiers.to_string(index=False)); print(camp.to_string(index=False)); print(mgrs.to_string(index=False))
    print(monthly.to_string(index=False))


if __name__ == "__main__":
    main()
