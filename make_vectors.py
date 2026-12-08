"""Rebuild both HW4 tables offline. Run python make_vectors.py beside data/ and external.parquet."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
FINAL = "2026-03-02"
D = 14


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def percentile(values):
    if len(values) <= 1:
        return np.zeros(len(values))
    return 2 * (rankdata(values) - 1) / (len(values) - 1) - 1


@dataclass
class History:
    stocks: pd.DataFrame
    managers: pd.Index
    quarters: list
    owned: np.ndarray
    filed: np.ndarray
    trading: np.ndarray


def read_history(data, cutoff):
    stocks = pd.read_csv(data / "companies.csv").set_index("stock_id").sort_index()
    managers = pd.Index(
        pd.read_csv(
            data / "manager_info.csv", usecols=["manager_id"]
        ).manager_id.sort_values()
    )
    filings = pd.read_csv(data / "filings.csv")
    holdings = pd.read_csv(
        data / "holdings.csv",
        usecols=["quarter_end", "manager_id", "stock_id", "filing_date"],
    )
    filings = filings.loc[filings.filing_date <= cutoff]
    holdings = holdings.loc[holdings.filing_date <= cutoff]
    quarters = sorted(filings.quarter_end.unique())
    owned, filed, trading = [], [], []
    for quarter in quarters:
        rows = holdings[holdings.quarter_end == quarter]
        report = filings[filings.quarter_end == quarter]
        assert rows.manager_id.isin(report.manager_id).all()
        matrix = rows.assign(held=True).pivot(
            index="manager_id", columns="stock_id", values="held"
        )
        matrix = matrix.reindex(index=managers, columns=stocks.index)
        owned.append(matrix.notna().to_numpy())
        filed.append(managers.isin(report.manager_id))
        trading.append((stocks.listing_date.fillna("1900-01-01") <= quarter).to_numpy())
    return History(
        stocks, managers, quarters, np.array(owned), np.array(filed), np.array(trading)
    )


def public_by(rows, deadline):
    accepted = pd.to_datetime(rows.acceptance_et.str[:8], format="%Y%m%d").dt.strftime(
        "%Y-%m-%d"
    )
    return (
        (rows.filing_date <= deadline)
        & (accepted <= deadline)
        & (rows.available_date <= deadline)
    )


def public_features(h, external, cutoff, listing_updates=()):
    table = external.loc[external.stock_id.notna()]
    prelisting = (
        pd.to_datetime(h.stocks.listing_date) - pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%d")
    caps = prelisting.fillna(cutoff).clip(upper=cutoff)
    future = h.stocks.index.isin(listing_updates)
    if cutoff == FINAL:
        future |= h.stocks.status.eq("ipo_2026").to_numpy()
    if future.any():
        assert (h.stocks.listing_date[future] > cutoff).all() and not h.owned[
            :, :, future
        ].any()
        caps[future] = prelisting[future]
    table = table[public_by(table, table.stock_id.map(caps))]
    ordered = table.sort_values(["available_date", "acceptance_et", "accession"])
    latest = (
        ordered.drop_duplicates("stock_id", keep="last")
        .set_index("stock_id")
        .reindex(h.stocks.index)
    )
    if "embedding" in ordered:
        usable = ordered[ordered.embedding.notna()]
        text_rows = (
            usable.drop_duplicates("stock_id", keep="last")
            .set_index("stock_id")
            .reindex(h.stocks.index)
        )
        for column in ["embedding", "masked_passage"]:
            latest[column] = text_rows[column]
        latest["text_accession"] = text_rows.accession
        latest["text_available_date"] = text_rows.available_date
    return latest


def ownership_matrix(h):
    ages = np.arange(len(h.quarters) - 1, -1, -1)
    weights = 0.5 ** ages[:, None, None]
    observed = h.filed[:, :, None] & h.trading[:, None, :]
    denominator = (weights * observed).sum(axis=0)
    return (weights * h.owned).sum(axis=0) / np.maximum(denominator, 1e-12)


def factors(matrix):
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    # Pin each axis to its largest manager entry, for consistent signs across BLAS builds.
    axes = np.arange(D)
    sign = np.sign(u[np.abs(u[:, :D]).argmax(axis=0), axes])
    scale = np.sqrt(singular[:D]) * sign
    return u[:, :D] * scale, vt[:D].T * scale


def taste_geometry(matrix):
    managers, items = factors(matrix)
    taste = unit(managers)
    empty = ~matrix.any(axis=1)
    taste[empty] = unit(taste[~empty].mean(axis=0, keepdims=True))
    # Preserve the binary basis for warm ranking. Learn the cold targets from
    # affinities that put more weight on unusual holdings.
    frequency = (matrix > 0).sum(axis=0)
    idf = 1 + np.log((1 + len(matrix)) / (1 + frequency))
    weighted_managers, weighted_items = factors(unit(matrix * idf))
    weighted_taste = unit(weighted_managers)
    weighted_taste[empty] = 0
    affinities = weighted_taste @ unit(weighted_items).T
    targets = np.linalg.lstsq(taste, affinities, rcond=None)[0].T
    return taste, unit(items), targets


def centered_rank(values):
    known = np.isfinite(values)
    ranks = np.zeros(len(values))
    ranks[known] = percentile(values[known])
    return ranks


def ipo_appetite(h, external, cutoff):
    counts = np.zeros(len(h.managers))
    reported = np.zeros(len(h.managers), dtype=bool)
    for j, row in enumerate(h.stocks.itertuples()):
        if row.status != "ipo_2025H2":
            continue
        first_quarter = str(pd.Period(row.listing_date, freq="Q").end_time.date())
        if first_quarter in h.quarters:
            t = h.quarters.index(first_quarter)
            counts += h.owned[t, :, j]
            reported |= h.filed[t]
    if reported.any():
        return centered_rank(np.where(reported, counts, np.nan))

    reports = external.loc[external.manager_id.isin(h.managers)]
    valid = reports.loc[public_by(reports, cutoff)]
    snapshots = {
        (r.manager_id, r.quarter_end): set(r.codes)
        for r in valid.itertuples()
        if r.quarter_end in h.quarters
    }
    proxy = np.full(len(h.managers), np.nan)
    if len(h.quarters) >= 2:
        before, after = h.quarters[-2:]
        both = [
            m
            for m in h.managers
            if (m, before) in snapshots and (m, after) in snapshots
        ]
        if both:
            previous = set.union(*(snapshots[m, before] for m in both))
            for i, m in enumerate(h.managers):
                if m in both:
                    proxy[i] = len(snapshots[m, after] - previous)
            return centered_rank(proxy)
    # A one-quarter fold has no change history. Use its established-stock share.
    established = h.stocks.status.eq("established").to_numpy()
    for i, m in enumerate(h.managers):
        for t in reversed(range(len(h.quarters))):
            portfolio = snapshots.get((m, h.quarters[t]))
            if portfolio:
                proxy[i] = -h.owned[t, i, established].sum() / len(portfolio)
                break
    return centered_rank(proxy)


def sic_kernel(features):
    codes = features.sic.fillna("").astype(str)
    kernel = np.zeros((len(codes), len(codes)))
    for length in [1, 2, 4]:
        prefix = codes.str[:length].to_numpy()
        kernel += (prefix[:, None] == prefix) & (prefix[:, None] != "")
    return kernel / 3


def filing_kernel(features, trained):
    vectors = np.zeros((len(features), 768))
    available = features.embedding.notna().to_numpy()
    if not (trained & available).any():
        return sic_kernel(features)
    vectors[available] = np.stack(features.loc[available, "embedding"])
    # The mean and the regression both use only stocks with observed holdings.
    center = vectors[trained & available].mean(axis=0)
    vectors[available] = unit(vectors[available] - center)
    return (sic_kernel(features) + vectors @ vectors.T) / 2


def ridge_directions(kernel, trained, targets):
    known = np.flatnonzero(trained)
    residuals = targets - targets.mean(axis=0)
    coefficients = np.linalg.solve(
        kernel[np.ix_(known, known)] + np.eye(len(known)), residuals
    )
    prediction = kernel[:, known] @ coefficients
    return prediction / np.maximum(1, np.linalg.norm(prediction, axis=1, keepdims=True))


def assemble(trained, taste, warm_directions, predicted, appetite_rank):
    appetite = 0.75 * appetite_rank
    managers = np.zeros((len(taste), 16))
    managers[:, :D] = taste * np.sqrt(1 - appetite[:, None] ** 2)
    managers[:, D] = appetite

    cold = ~trained
    stocks = np.zeros((len(trained), 16))
    stocks[trained, :D] = warm_directions
    stocks[cold, :D] = 0.8 * predicted[cold]
    stocks[cold, D] = 0.6
    stocks[cold, -1] = np.sqrt(np.maximum(0, 1 - np.square(stocks[cold]).sum(axis=1)))
    return stocks, managers


def build(h, features, external, cutoff):
    ownership = ownership_matrix(h)
    trained = ownership.sum(axis=0) > 0
    taste, warm, targets = taste_geometry(ownership[:, trained])
    kernel = filing_kernel(features, trained)
    predicted = ridge_directions(kernel, trained, targets)
    appetite = ipo_appetite(h, external, cutoff)
    return assemble(trained, taste, warm, predicted, appetite)


def write_vectors(rows, ids, dest):
    table = pd.DataFrame(rows, index=ids, columns=[f"d{j}" for j in range(1, 17)])
    table.to_csv(dest, float_format="%.17g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    h = read_history(BASE / "data", FINAL)
    external = pd.read_parquet(BASE / "external.parquet")
    features = public_features(h, external, FINAL)
    stocks, managers = build(h, features, external, FINAL)
    write_vectors(stocks, h.stocks.index, args.output / "stocks.csv")
    write_vectors(managers, h.managers, args.output / "managers.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
