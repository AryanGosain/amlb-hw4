"""Collect dated information tables within a 30-minute overall network budget."""

import html
import json
import re
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from lxml import etree

from fetch_external import iso
from sec_cache import get

BASE = Path(__file__).resolve().parent
DEST = BASE / "research" / "portfolios.parquet"


def report_index(cik, dates):
    index = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))

    def extract(rows):
        return pd.DataFrame(
            {
                k: rows[k]
                for k in ["form", "reportDate", "filingDate", "accessionNumber"]
            }
        )

    rows = extract(index["filings"]["recent"])
    for part in index["filings"]["files"]:
        if rows.filingDate.min() <= min(dates):
            break
        rows = pd.concat(
            [
                rows,
                extract(
                    json.loads(get("https://data.sec.gov/submissions/" + part["name"]))
                ),
            ]
        )
    return rows[rows.form.isin(["13F-HR", "13F-HR/A"])]


def parse_positions(xml):
    root = etree.fromstring(
        xml, parser=etree.XMLParser(resolve_entities=False, no_network=True)
    )
    codes = set()
    for row in root.iter("{*}infoTable"):
        if (
            row.findtext("{*}putCall")
            or row.findtext("{*}shrsOrPrnAmt/{*}sshPrnamtType") != "SH"
        ):
            continue
        cusip = (row.findtext("{*}cusip") or "").strip().upper()
        if len(cusip) == 9:
            codes.add(cusip)
    return sorted(codes)


def fetch_report(cik, manager, report, quarter, date):
    acc = report.accessionNumber
    folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/"
    header = folder + acc + "-index-headers.html"
    raw = get(header).decode(errors="replace")
    filed = iso(re.search(r"<FILING-DATE>(\d{8})", raw)[1])
    accepted = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", raw)[1]
    period = iso(re.search(r"<PERIOD>(\d{8})", raw)[1])
    if filed != date or max(filed, iso(accepted)) > "2026-03-02" or period != quarter:
        raise ValueError("inconsistent report dates")
    documents = re.findall(
        r"<DOCUMENT>(.*?)</DOCUMENT>", html.unescape(raw), re.DOTALL | re.IGNORECASE
    )
    names = [
        re.search(r"<FILENAME>([^\r\n<]+)", doc)[1].strip()
        for doc in documents
        if re.search(r"<TYPE>INFORMATION TABLE\s", doc, re.IGNORECASE)
    ]
    if len(names) != 1:
        raise ValueError(f"{len(names)} information tables")
    url = folder + quote(names[0])
    codes = parse_positions(get(url))
    if not codes:
        raise ValueError("no share positions")
    return {
        "manager_id": manager,
        "sec_cik": cik,
        "quarter_end": quarter,
        "accession": acc,
        "form": report.form,
        "header_url": header,
        "document_url": url,
        "filing_date": filed,
        "acceptance_et": accepted,
        "available_date": max(filed, iso(accepted)),
        "codes": codes,
    }


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    saved = pd.read_parquet(DEST).to_dict("records") if DEST.exists() else []
    done = {(r["manager_id"], r["quarter_end"]) for r in saved}
    reports = pd.read_csv(BASE / "data" / "filings.csv")
    managers = pd.read_csv(
        BASE / "data" / "manager_info.csv", usecols=["manager_id", "sec_cik"]
    )
    for m in managers.itertuples():
        if time.monotonic() - start > 29 * 60:
            print("Network budget reached", flush=True)
            break
        jobs = reports[
            (reports.manager_id == m.manager_id) & (reports.filing_date <= "2026-03-02")
        ]
        try:
            rows = report_index(m.sec_cik, jobs.filing_date.tolist())
            for job in jobs.itertuples():
                if (m.manager_id, job.quarter_end) in done:
                    continue
                match = rows[
                    (rows.reportDate == job.quarter_end)
                    & (rows.filingDate == job.filing_date)
                ]
                # A partial/new-holdings amendment is not a full portfolio snapshot.
                match = match[match.form == "13F-HR"]
                if len(match) != 1:
                    continue
                try:
                    saved.append(
                        fetch_report(
                            m.sec_cik,
                            m.manager_id,
                            match.iloc[0],
                            job.quarter_end,
                            job.filing_date,
                        )
                    )
                except (OSError, RuntimeError, ValueError, etree.LxmlError) as error:
                    print(m.manager_id, job.quarter_end, str(error), flush=True)
        except (OSError, RuntimeError, ValueError, etree.LxmlError) as error:
            print(m.manager_id, str(error), flush=True)
        if int(m.manager_id[1:]) % 20 == 0:
            pd.DataFrame(saved).to_parquet(DEST, index=False)
            print("Through", m.manager_id, "valid reports", len(saved), flush=True)
    if saved:
        pd.DataFrame(saved).to_parquet(DEST, index=False)
    print(
        "Done",
        len(saved),
        "reports, seconds",
        round(time.monotonic() - start),
        flush=True,
    )


if __name__ == "__main__":
    main()
