#!/usr/bin/env python3
"""
Censere IPO-company annual feature scraper.

Input:
  CSV or pandas DataFrame with at least one of: cik, ticker, company_name.
  For reliable SEC matching, prefer CIK. For market data, provide ticker.
  Optional: ipo_date, start_date, end_date.

Output:
  One row per company per annual snapshot (maximum 10 by default), with
  the requested 40 Censere feature columns plus identifiers and provenance.

Sources:
  - SEC submissions + Company Facts XBRL API (requires a descriptive User-Agent)
  - Yahoo Finance via yfinance for historical daily prices (unofficial interface)

Important:
  SEC XBRL only contains what a company actually reported. TAM, market share,
  customer metrics, funding history, competitor revenue, company age and many
  workforce/operating metrics are not consistently available from standardized
  SEC facts. Those columns are returned as NA unless a matching reported fact
  can be found. This script does not invent or infer missing values.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

try:
    import yfinance as yf
except ImportError:
    yf = None

SEC_TICKER_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

FEATURES = [
    "annual_revenue", "revenue_growth", "gross_profit", "gross_profit_margin",
    "ebitda", "ebitda_margin", "operating_income", "net_income",
    "free_cash_flow", "operating_cash_flow", "total_assets", "total_liabilities",
    "total_debt", "cash_and_equivalents", "shareholders_equity", "current_ratio",
    "debt_to_equity", "return_on_assets", "return_on_equity", "capex",
    "employee_count", "employee_growth", "revenue_per_employee", "company_age_years",
    "customer_count", "customer_growth", "customer_retention", "arr",
    "tam", "industry_growth_rate", "market_share", "market_share_growth",
    "competitor_revenue", "geographic_market_exposure", "total_funding_raised",
    "latest_funding_valuation", "market_cap", "enterprise_value", "pe_ratio",
    "ev_to_ebitda",
]

# Candidate SEC XBRL tags. A candidate is used only if it exists in the issuer's facts.
TAG_CANDIDATES = {
    "annual_revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax",
                       "Revenues", "SalesRevenueNet"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "cash_and_equivalents": ["CashAndCashEquivalentsAtCarryingValue",
                             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "shareholders_equity": ["StockholdersEquity"],
    "total_debt": ["LongTermDebtAndFinanceLeaseObligationsCurrent",
                   "LongTermDebtCurrent", "ShortTermBorrowings",
                   "LongTermDebtAndFinanceLeaseObligationsNoncurrent",
                   "LongTermDebtNoncurrent", "LongTermDebt"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "employee_count": ["EntityNumberOfEmployees"],
    "customer_count": ["NumberOfCustomers"],
    "arr": ["RevenueRemainingPerformanceObligation"],
}

FLOW_FEATURES = {
    "annual_revenue", "gross_profit", "operating_income", "net_income",
    "operating_cash_flow", "capex"
}


def clean_cik(value: Any) -> str | None:
    if pd.isna(value):
        return None
    digits = re.sub(r"\D", "", str(value))
    return digits.zfill(10) if digits else None


def load_companies(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    lower = {str(c).lower(): c for c in df.columns}
    for required in ("cik", "ticker", "company_name"):
        if required not in lower:
            df[required] = pd.NA
        else:
            df[required] = df[lower[required]]
    for optional in ("ipo_date", "start_date", "end_date"):
        if optional not in lower:
            df[optional] = pd.NA
        else:
            df[optional] = df[lower[optional]]
    df["cik"] = df["cik"].map(clean_cik)
    df["ticker"] = df["ticker"].astype("string").str.upper().str.strip()
    return df


class CensereFeatureScraper:
    def __init__(self, user_agent: str, pause: float = 0.12):
        if not user_agent or "@" not in user_agent:
            raise ValueError("Provide a descriptive SEC User-Agent including a contact email.")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.pause = pause
        self.ticker_map: dict[str, dict] | None = None

    def get_json(self, url: str) -> dict:
        response = self.session.get(url, timeout=40)
        response.raise_for_status()
        time.sleep(self.pause)
        return response.json()

    def resolve_cik(self, row: pd.Series) -> str | None:
        if row.get("cik"):
            return clean_cik(row["cik"])
        if self.ticker_map is None:
            data = self.get_json(SEC_TICKER_URL)
            self.ticker_map = {
                str(v["ticker"]).upper(): {"cik": str(v["cik_str"]).zfill(10),
                                           "name": v["title"]}
                for v in data.values()
            }
        ticker = str(row.get("ticker", "")).upper()
        return self.ticker_map.get(ticker, {}).get("cik")

    @staticmethod
    def _facts_frame(companyfacts: dict) -> pd.DataFrame:
        records = []
        facts_root = companyfacts.get("facts", {})
        for taxonomy, concepts in facts_root.items():
            for tag, details in concepts.items():
                units = details.get("units", {})
                for unit, observations in units.items():
                    for obs in observations:
                        records.append({
                            "taxonomy": taxonomy, "tag": tag, "unit": unit,
                            "value": obs.get("val"), "start": obs.get("start"),
                            "end": obs.get("end"), "filed": obs.get("filed"),
                            "form": obs.get("form"), "fy": obs.get("fy"),
                            "fp": obs.get("fp"), "accn": obs.get("accn"),
                        })
        return pd.DataFrame(records)

    @staticmethod
    def _select_fact(facts: pd.DataFrame, tags: list[str], asof: str,
                     annual_only: bool = False):
        if facts.empty:
            return None
        f = facts[facts["tag"].isin(tags)].copy()
        if f.empty:
            return None
        f = f[(f["filed"].notna()) & (f["filed"] <= asof) &
              (f["end"].notna()) & (f["end"] <= asof)]
        if f.empty:
            return None
        if annual_only:
            # Annual duration facts are usually 10-K/20-F and ~9-15 months long.
            f["duration"] = (
                pd.to_datetime(f["end"], errors="coerce") -
                pd.to_datetime(f["start"], errors="coerce")
            ).dt.days
            f = f[(f["duration"].isna()) | f["duration"].between(250, 400)]
            if f.empty:
                return None
        # Prefer the most recently filed observation available at the snapshot date,
        # then the latest period end. Keep the latest filing version for that period.
        f = f.sort_values(["end", "filed"])
        return f.iloc[-1]["value"]

    def _market_data(self, ticker: str | None, asof: str) -> dict:
        """As-traded closing price on the last trading day on or before `asof`.

        yfinance's `Close` is retroactively split-adjusted. SEC share counts are
        reported as of their own date (not split-adjusted), so we undo any splits
        that happened after the price date to get the price that actually traded.
        """
        result = {"share_price": None, "price_date": None}
        if pd.isna(ticker) or not ticker or yf is None:
            return result
        try:
            day = min(pd.Timestamp(asof), pd.Timestamp.today().normalize())
            tk = yf.Ticker(str(ticker))
            hist = tk.history(
                start=(day - pd.Timedelta(days=12)).strftime("%Y-%m-%d"),
                end=(day + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                auto_adjust=False,
            )
            close_series = hist["Close"].dropna() if not hist.empty else hist
            if close_series.empty:
                return result
            price_ts = close_series.index[-1]
            if getattr(price_ts, "tzinfo", None) is not None:
                price_ts = price_ts.tz_localize(None)
            price_ts = price_ts.normalize()
            close = float(close_series.iloc[-1])

            split_factor = 1.0
            splits = tk.splits
            if splits is not None and len(splits) > 0:
                idx = splits.index
                if getattr(idx, "tz", None) is not None:
                    idx = idx.tz_localize(None)
                later = splits[idx.normalize() > price_ts]
                later = later[later > 0]
                if len(later) > 0:
                    split_factor = float(later.prod())

            result["share_price"] = close * split_factor
            result["price_date"] = price_ts.strftime("%Y-%m-%d")
            return result
        except Exception as exc:
            logging.warning("Market data unavailable for %s at %s: %s", ticker, asof, exc)
            return result

    @staticmethod
    def _shares_outstanding_at(facts: pd.DataFrame, asof: str,
                               max_gap_days: int = 120,
                               allow_lookahead: bool = True) -> dict | None:
        """Shares outstanding reported for the date closest to `asof`.

        Uses the dei cover-page count (EntityCommonStockSharesOutstanding) and the
        balance-sheet count (us-gaap CommonStockSharesOutstanding), whichever has a
        period date nearest `asof`. If a cover page lists several share classes for
        the same period, the distinct values are summed.

        allow_lookahead=True accepts a fact filed after `asof` (e.g. the 10-K filed
        in February that reports shares as of December 31). Set False for strict
        "only what was public on that date".
        """
        if facts.empty:
            return None
        wanted = (
            ((facts["tag"] == "EntityCommonStockSharesOutstanding") & (facts["taxonomy"] == "dei")) |
            ((facts["tag"] == "CommonStockSharesOutstanding") & (facts["taxonomy"] == "us-gaap"))
        ) & (facts["unit"] == "shares")
        f = facts[wanted].copy()
        f = f[f["value"].notna() & f["end"].notna()]
        if f.empty:
            return None

        asof_ts = pd.Timestamp(asof)
        f["end_dt"] = pd.to_datetime(f["end"], errors="coerce")
        f["filed_dt"] = pd.to_datetime(f["filed"], errors="coerce")
        f = f[f["end_dt"].notna()]
        if not allow_lookahead:
            f = f[f["filed_dt"].notna() & (f["filed_dt"] <= asof_ts)]
        f["gap"] = (f["end_dt"] - asof_ts).dt.days.abs()
        f = f[f["gap"] <= max_gap_days]
        if f.empty:
            return None

        f["pref"] = (f["tag"] != "CommonStockSharesOutstanding").astype(int)
        best = f.sort_values(["gap", "pref", "filed_dt"]).iloc[0]
        same = f[(f["end_dt"] == best["end_dt"]) & (f["tag"] == best["tag"])]
        latest_accn = same.sort_values("filed_dt").iloc[-1]["accn"]
        same = same[same["accn"] == latest_accn]
        values = same["value"].astype(float).unique()
        return {
            "shares": float(values.sum()),
            "as_of": best["end_dt"].strftime("%Y-%m-%d"),
            "n_classes": int(len(values)),
            "tag": best["tag"],
        }

    def market_cap_at(self, facts: pd.DataFrame, ticker: str | None, asof: str,
                      max_gap_days: int = 120, allow_lookahead: bool = True) -> dict:
        """Market cap at `asof` = as-traded close on that date x shares outstanding
        reported for (approximately) that date. Returns None for market_cap rather
        than guessing if either input is missing."""
        out = {
            "market_cap": None, "share_price": None, "price_date": None,
            "shares_outstanding": None, "shares_as_of": None, "market_cap_note": None,
        }
        out.update(self._market_data(ticker, asof))
        shares = self._shares_outstanding_at(
            facts, asof, max_gap_days=max_gap_days, allow_lookahead=allow_lookahead
        )
        if shares:
            out["shares_outstanding"] = shares["shares"]
            out["shares_as_of"] = shares["as_of"]

        if out["share_price"] is None:
            out["market_cap_note"] = "no price data"
        elif shares is None:
            out["market_cap_note"] = f"no share count within {max_gap_days} days of {asof}"
        else:
            out["market_cap"] = out["share_price"] * shares["shares"]
            notes = []
            if shares["n_classes"] > 1:
                notes.append(f"{shares['n_classes']} share classes summed, priced at one ticker")
            gap = abs((pd.Timestamp(shares["as_of"]) - pd.Timestamp(asof)).days)
            if gap > 45:
                notes.append(f"share count is {gap} days from snapshot")
            out["market_cap_note"] = "; ".join(notes) or None
        return out

    def scrape_company(self, row: pd.Series, max_years: int = 10) -> list[dict]:
        cik = self.resolve_cik(row)
        if not cik:
            logging.warning("Could not resolve CIK for %s", row.get("company_name"))
            return []

        companyfacts = self.get_json(SEC_FACTS_URL.format(cik=cik))
        facts = self._facts_frame(companyfacts)
        if facts.empty:
            logging.warning("No SEC XBRL facts for CIK %s", cik)
            return []

        ipo = row.get("ipo_date")
        start_value = row.get("start_date")
        end_value = row.get("end_date")
        first_filing = pd.to_datetime(facts["filed"], errors="coerce").min()
        start_year = (pd.to_datetime(ipo).year if pd.notna(ipo) else
                      pd.to_datetime(start_value).year if pd.notna(start_value) else
                      int(first_filing.year))
        end_year = (pd.to_datetime(end_value).year if pd.notna(end_value) else
                    date.today().year)
        years = list(range(start_year, end_year + 1))[-max_years:]

        rows = []
        for year in years:
            asof = f"{year}-12-31"
            out = {
                "cik": cik,
                "company_name": row.get("company_name") or companyfacts.get("entityName"),
                "ticker": row.get("ticker"),
                "snapshot_date": asof,
                "data_source": "SEC Company Facts + Yahoo Finance",
            }

            for feature, tags in TAG_CANDIDATES.items():
                out[feature] = self._select_fact(
                    facts, tags, asof, annual_only=(feature in FLOW_FEATURES)
                )

            # Calculate derived financial metrics.
            rev = out.get("annual_revenue")
            gross = out.get("gross_profit")
            op_income = out.get("operating_income")
            net = out.get("net_income")
            assets = out.get("total_assets")
            liabilities = out.get("total_liabilities")
            debt = out.get("total_debt")
            cash = out.get("cash_and_equivalents")
            equity = out.get("shareholders_equity")
            ocf = out.get("operating_cash_flow")
            capex = out.get("capex")

            def ratio(a, b):
                try:
                    return float(a) / float(b) if a is not None and b not in (None, 0) else None
                except (TypeError, ValueError, ZeroDivisionError):
                    return None

            out["gross_profit_margin"] = ratio(gross, rev)
            out["ebitda"] = None  # Not reliably standardized; do not silently approximate.
            out["ebitda_margin"] = None
            out["free_cash_flow"] = (
                float(ocf) - abs(float(capex))
                if ocf is not None and capex is not None else None
            )
            out["current_ratio"] = None  # Requires current assets and current liabilities.
            out["debt_to_equity"] = ratio(debt, equity)
            out["return_on_assets"] = ratio(net, assets)
            out["return_on_equity"] = ratio(net, equity)
            out["revenue_per_employee"] = ratio(rev, out.get("employee_count"))
            out["enterprise_value"] = (
                None  # EV needs a reliable point-in-time market cap.
            )
            out["pe_ratio"] = None
            out["ev_to_ebitda"] = None
            out["company_age_years"] = None  # IPO date is not founding date.
            out["employee_growth"] = None
            out["customer_growth"] = None
            out["customer_retention"] = None
            out["tam"] = None
            out["industry_growth_rate"] = None
            out["market_share"] = None
            out["market_share_growth"] = None
            out["competitor_revenue"] = None
            out["geographic_market_exposure"] = None
            out["total_funding_raised"] = None
            out["latest_funding_valuation"] = None

            # Revenue growth uses the immediately preceding annual snapshot where available.
            prior = self._select_fact(
                facts, TAG_CANDIDATES["annual_revenue"], f"{year-1}-12-31", annual_only=True
            )
            out["revenue_growth"] = (
                (float(rev) / float(prior)) - 1
                if rev is not None and prior not in (None, 0) else None
            )

            market = self.market_cap_at(facts, row.get("ticker"), asof)
            out.update(market)
            out["enterprise_value"] = (
                float(market["market_cap"]) + float(debt) - float(cash)
                if market["market_cap"] is not None and debt is not None and cash is not None
                else None
            )
            out["pe_ratio"] = (
                float(market["market_cap"]) / float(net)
                if market["market_cap"] is not None and net not in (None, 0) else None
            )
            out["ev_to_ebitda"] = (
                float(out["enterprise_value"]) / float(out["ebitda"])
                if out["enterprise_value"] is not None and out["ebitda"] not in (None, 0)
                else None
            )
            rows.append(out)
        return rows

    def run(self, companies: pd.DataFrame, max_years: int = 10) -> pd.DataFrame:
        all_rows = []
        for i, row in companies.iterrows():
            label = row.get("ticker") or row.get("company_name") or row.get("cik")
            logging.info("Processing %s (%s/%s)", label, len(all_rows) + 1, len(companies))
            try:
                all_rows.extend(self.scrape_company(row, max_years=max_years))
            except Exception as exc:
                logging.exception("Failed company %s: %s", label, exc)
        result = pd.DataFrame(all_rows)
        if not result.empty:
            # Ensure all requested feature names exist even when unavailable.
            for feature in FEATURES:
                if feature not in result:
                    result[feature] = pd.NA
            ordered = ["cik", "company_name", "ticker", "snapshot_date"] + FEATURES + [
                c for c in result.columns
                if c not in {"cik", "company_name", "ticker", "snapshot_date"} | set(FEATURES)
            ]
            result = result.reindex(columns=ordered)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV with cik and/or ticker columns")
    parser.add_argument("--output", default="censere_annual_features.csv")
    parser.add_argument("--user-agent", required=True, help='e.g. "Censere Research contact@example.com"')
    parser.add_argument("--max-years", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--pause", type=float, default=0.12)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    companies = load_companies(args.input)
    scraper = CensereFeatureScraper(args.user_agent, pause=args.pause)
    result = scraper.run(companies, max_years=args.max_years)
    result.to_csv(args.output, index=False)
    logging.info("Saved %s company-year rows to %s", len(result), args.output)


if __name__ == "__main__":
    main()
