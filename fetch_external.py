"""Prepare dated EDGAR features online. No part of this script runs during the rebuild."""

import argparse
import html
import json
import re
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from sec_cache import get

BASE = Path(__file__).resolve().parent
HEADERS = BASE / "research" / "headers.parquet"
FINAL = "2026-03-02"
VALID = "2025-08-15"
EARLY = "2025-06-30"
REG = {"S-1", "S-1/A", "F-1", "F-1/A", "424B4"}
ANNUAL = {"10-K", "20-F", "40-F"}


def iso(day):
    return f"{day[:4]}-{day[4:6]}-{day[6:8]}"


def deadlines(company):
    if company.status == "established":
        return [EARLY, VALID, "2025-11-17", FINAL]
    preipo = str((pd.Timestamp(company.listing_date) - pd.Timedelta(days=1)).date())
    if company.status == "ipo_2026":
        return [preipo]
    return sorted({min(day, preipo) for day in [EARLY, VALID, "2025-11-17", FINAL]})


def file_rows(payload):
    return pd.DataFrame(
        {
            key: payload[key]
            for key in ["accessionNumber", "filingDate", "acceptanceDateTime", "form"]
        }
    )


def submissions(cik, oldest, wanted):
    root = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    index = json.loads(get(root))
    filings = index["filings"]
    rows = file_rows(filings["recent"])
    for part in filings["files"]:
        if not rows[(rows.filingDate <= oldest) & rows.form.isin(wanted)].empty:
            break
        if part["filingFrom"] <= oldest:
            extra = json.loads(get("https://data.sec.gov/submissions/" + part["name"]))
            rows = pd.concat([rows, file_rows(extra)], ignore_index=True)
    return rows


def primary_filename(raw, form):
    documents = re.findall(
        r"<DOCUMENT>(.*?)</DOCUMENT>", html.unescape(raw), re.DOTALL | re.IGNORECASE
    )
    for doc in documents:
        kind = re.search(r"<TYPE>([^\r\n<]+)", doc, re.IGNORECASE)
        filename = re.search(r"<FILENAME>([^\r\n<]+)", doc, re.IGNORECASE)
        if kind and filename and kind[1].strip().upper() == form.upper():
            return filename[1].strip()
    raise ValueError("no primary document matching the archived filing form")


def dated_header(company, row, cutoff):
    acc = row.accessionNumber
    folder = f"https://www.sec.gov/Archives/edgar/data/{company.sec_cik}/{acc.replace('-', '')}/"
    url = folder + acc + "-index-headers.html"
    raw = get(url).decode("utf8", errors="replace")
    accepted = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", raw, re.IGNORECASE)
    filed = re.search(r"<FILING-DATE>(\d{8})", raw, re.IGNORECASE)
    if not (accepted and filed):
        raise ValueError("missing header dates")
    filing_date = iso(filed[1])
    acceptance = accepted[1]
    if filing_date != row.filingDate or max(iso(acceptance), filing_date) > cutoff:
        raise ValueError("inadmissible header dates")
    blocks = re.findall(
        r"<COMPANY-DATA>(.*?)</COMPANY-DATA>", raw, re.IGNORECASE | re.DOTALL
    )
    sic = name = ""
    for block in blocks:
        cik = re.search(r"<CIK>(\d+)", block, re.IGNORECASE)
        if cik and int(cik[1]) == company.sec_cik:
            match = re.search(r"<ASSIGNED-SIC>(\d{4})", block, re.IGNORECASE)
            sic = match[1] if match else ""
            match = re.search(r"<CONFORMED-NAME>([^\r\n<]+)", block, re.IGNORECASE)
            name = html.unescape(match[1]).strip() if match else ""
            break
    return {
        "stock_id": company.stock_id,
        "sec_cik": company.sec_cik,
        "form": row.form,
        "accession": acc,
        "filing_date": filing_date,
        "acceptance_et": acceptance,
        "available_date": max(filing_date, iso(acceptance)),
        "header_url": url,
        "document_url": folder + quote(primary_filename(raw, row.form)),
        "sic": sic,
        "filed_name": name,
    }


def collect_headers():
    companies = pd.read_csv(BASE / "data/companies.csv")
    records = []
    for company in companies.itertuples():
        wanted = ANNUAL if company.status == "established" else REG
        dates = deadlines(company)
        try:
            rows = submissions(company.sec_cik, dates[0], wanted)
        except (OSError, RuntimeError, ValueError) as error:
            print(company.stock_id, str(error), flush=True)
            continue
        rows = rows[rows.form.isin(wanted)].sort_values(
            ["filingDate", "acceptanceDateTime"], ascending=False
        )
        for day in dates:
            selected = rows[rows.filingDate <= day]
            for row in selected.head(6).itertuples():
                try:
                    records.append(dated_header(company, row, day))
                    break
                except (OSError, RuntimeError, ValueError) as error:
                    print(company.stock_id, row.accessionNumber, str(error), flush=True)
        if len(records) and int(company.stock_id[1:]) % 10 == 0:
            print(company.stock_id, len(records), flush=True)
    table = pd.DataFrame(records).drop_duplicates(["stock_id", "accession"])
    HEADERS.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(HEADERS, index=False)
    print(
        "Dated features:",
        len(table),
        "filings for",
        table.stock_id.nunique(),
        "stocks",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["headers"])
    args = parser.parse_args()
    collect_headers()
