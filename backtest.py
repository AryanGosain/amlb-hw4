"""Historical scoring. Only the evaluator sees September and December outcomes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BASE = Path(__file__).resolve().parent
DECISION = "2025-08-15"
ORIGIN = "2025-06-30"
HORIZON = "2025-12-31"


def auc(labels, scores):
    labels = np.asarray(labels, bool)
    positive = labels.sum()
    negative = len(labels) - positive
    if min(positive, negative) == 0:
        return np.nan
    ranks = rankdata(scores)
    return (ranks[labels].sum() - positive * (positive + 1) / 2) / (positive * negative)


def position_matrix(rows, managers, stocks, value="shares"):
    pivot = rows.pivot(index="manager_id", columns="stock_id", values=value)
    return pivot.reindex(index=managers, columns=stocks).fillna(0).to_numpy()


def split_candidates(before, after):
    """Flag common share conversions among continuing holders, for scoring only."""
    flags = []
    for j in range(before.shape[1]):
        both = (before[:, j] > 0) & (after[:, j] > 0)
        ratios = after[both, j] / before[both, j]
        if len(ratios) < 5:
            continue
        common = [0.1, 0.2, 0.25, 1 / 3, 0.5, 1.5, 2, 3, 4, 5, 10]
        if any(np.isclose(ratios, r, rtol=0.025).mean() >= 0.6 for r in common):
            flags.append(j)
    return flags


@dataclass
class Evaluation:
    stocks: pd.DataFrame
    managers: pd.Index
    listings: list
    pairs: list
    warm_groups: list
    popularity: np.ndarray
    activity: np.ndarray
    actions: list

    def score(self, scores):
        # Restore mathematical ties lost at floating-point precision.
        scores = np.round(scores, 12)
        ipo = {
            self.stocks.index[j]: auc(held[valid], scores[valid, j])
            for j, valid, held in self.listings
        }
        pair = {}
        for a, b, own_a, own_b in self.pairs:
            diff = scores[:, a] - scores[:, b]
            margin = diff[own_a, None] - diff[own_b]
            pair[self.stocks.index[a], self.stocks.index[b]] = (
                margin > 1e-12
            ).mean() + 0.5 * (abs(margin) <= 1e-12).mean()
        warm = {}
        for i, groups in self.warm_groups:
            warm[self.managers[i]] = np.mean(
                [auc(held, scores[i, js]) for js, held in groups]
            )
        return [pd.Series(x, dtype=float) for x in (ipo, pair, warm)]


def prepare(data=BASE / "data", decision=DECISION, origin=ORIGIN, warm_subset="all"):
    stocks = pd.read_csv(data / "companies.csv").set_index("stock_id").sort_index()
    managers = pd.read_csv(
        data / "manager_info.csv", usecols=["manager_id"]
    ).manager_id.sort_values()
    managers = pd.Index(managers)
    holdings = pd.read_csv(data / "holdings.csv")
    reports = pd.read_csv(data / "filings.csv")

    def filed(quarter, cutoff):
        rows = reports[
            (reports.quarter_end == quarter) & (reports.filing_date <= cutoff)
        ]
        return managers.isin(rows.manager_id)

    def shares(quarter, cutoff):
        rows = holdings[
            (holdings.quarter_end == quarter) & (holdings.filing_date <= cutoff)
        ]
        return position_matrix(rows, managers, stocks.index)

    before = shares(origin, decision)
    after = shares(HORIZON, "2026-03-02")
    by_quarter = {}
    listings = []
    for j, row in enumerate(stocks.itertuples()):
        if row.status != "ipo_2025H2":
            continue
        quarter = str(pd.Period(row.listing_date, freq="Q").end_time.date())
        if quarter not in by_quarter:
            by_quarter[quarter] = (
                filed(quarter, "2026-03-02"),
                shares(quarter, "2026-03-02") > 0,
            )
        valid, holds = by_quarter[quarter]
        y = holds[:, j]
        if y[valid].sum() >= 3:
            listings.append((j, valid, y))
    pairs = []
    for k, (a, fa, ya) in enumerate(listings):
        for b, fb, yb in listings[k + 1 :]:
            common = fa & fb
            left, right = (
                np.flatnonzero(common & ya & ~yb),
                np.flatnonzero(common & yb & ~ya),
            )
            if len(left) and len(right):
                pairs.append((a, b, left, right))
    valid = filed(origin, decision) & filed(HORIZON, "2026-03-02")
    new = (before == 0) & (after > 0) & valid[:, None]
    actions = split_candidates(before[valid], after[valid])
    trading = stocks.listing_date.fillna("1900-01-01") <= origin
    if warm_subset == "prior_ipos":
        trading &= stocks.status.eq("ipo_2025H2")
    eligible = trading.to_numpy() & (new.sum(axis=0) >= 3)
    eligible[actions] = False
    pop = (before > 0).sum(axis=0)
    bins = pd.qcut(pop[eligible], 4, labels=False, duplicates="drop")
    warm_groups = []
    for i in np.flatnonzero(valid):
        groups = []
        for group in np.unique(bins):
            js = np.flatnonzero(eligible)[bins == group]
            js = js[before[i, js] == 0]
            y = new[i, js]
            if len(js) >= 3 and y.any() and not y.all():
                groups.append((js, y))
        if groups:
            warm_groups.append((i, groups))
    return Evaluation(
        stocks,
        managers,
        listings,
        pairs,
        warm_groups,
        pop,
        (before > 0).sum(axis=1),
        list(stocks.index[actions]),
    )


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-15)


def baselines(e):
    n, p = len(e.managers), len(e.stocks)
    rng = np.random.default_rng(42)
    yield "random", unit(rng.normal(size=(n, 16))) @ unit(rng.normal(size=(p, 16))).T
    # Each target depends only on public popularity. All unseen IPOs tie.
    yield "popularity", np.broadcast_to(e.popularity / max(e.popularity), (n, p))
    # Unit managers can realise these scores along the same stock axis.
    yield (
        "constant stock (breadth)",
        np.broadcast_to((e.activity / max(e.activity))[:, None], (n, p)),
    )


def report(name, scores, e):
    detail = e.score(scores)
    print(
        name,
        "  ".join(
            f"{x.mean():.6f} [{x.quantile(0.25):.3f}, {x.quantile(0.75):.3f}] n={len(x)}"
            for x in detail
        ),
        flush=True,
    )
    return detail


def main():
    import make_vectors as model
    from compare import fallback_tables, paired_intervals

    evaluation = prepare()
    h = model.read_history(BASE / "data", DECISION)
    external = pd.read_parquet(BASE / "external.parquet")
    f = model.public_features(h, external, DECISION)
    stocks, managers = model.build(h, f, external, DECISION)
    final = report("selected", unit(managers) @ unit(stocks).T, evaluation)
    stocks, managers = fallback_tables(h, f)
    fallback = report("fallback", unit(managers) @ unit(stocks).T, evaluation)
    for name, scores in baselines(evaluation):
        report(name, scores, evaluation)
    appetite = model.ipo_appetite(h, external, DECISION)
    common = np.broadcast_to(appetite[:, None], (len(h.managers), len(h.stocks)))
    report("constant stock (appetite)", common, evaluation)
    print("Paired differences and bootstrap 95% intervals (selected minus fallback):")
    print(paired_intervals(final, fallback).round(5))
    print("Approximate corporate-action exclusions:", evaluation.actions)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        main()
