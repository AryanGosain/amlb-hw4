"""Historical alternatives and paired uncertainty for the three grading rules."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import make_vectors as model
from backtest import BASE, DECISION, prepare, report, unit


def reverse_breadth(h):
    breadth = np.full(len(h.managers), np.nan)
    established = h.stocks.status.eq("established").to_numpy()
    for i in range(len(h.managers)):
        public = np.flatnonzero(h.filed[:, i])
        if len(public):
            breadth[i] = h.owned[public[-1], i, established].sum()
    return -model.centered_rank(breadth)


def log_value_matrix(h):
    holdings = pd.read_csv(BASE / "data" / "holdings.csv")
    holdings = holdings[holdings.filing_date <= DECISION]
    total = np.zeros((len(h.managers), len(h.stocks)))
    weight = np.zeros_like(total)
    for t, q in enumerate(h.quarters):
        rows = holdings[holdings.quarter_end == q]
        pivot = rows.pivot(index="manager_id", columns="stock_id", values="value_usd")
        values = (
            pivot.reindex(index=h.managers, columns=h.stocks.index).fillna(0).to_numpy()
        )
        decay = 0.5 ** (len(h.quarters) - t - 1)
        total += decay * h.owned[t] * (1 + np.log1p(values / 1e6))
        weight += decay * (h.filed[t, :, None] & h.trading[t, None, :])
    return total / np.maximum(weight, 1e-12)


def implicit_als(matrix):
    rng = np.random.default_rng(42)
    items = rng.normal(scale=0.1, size=(matrix.shape[1], model.D))
    penalty = 2 * np.eye(model.D)

    def update(data, fixed):
        gram = fixed.T @ fixed + penalty
        result = []
        for row in data:
            selected = row > 0
            chosen = fixed[selected]
            extra = 8 * row[selected]
            a = gram + (chosen.T * extra) @ chosen
            b = chosen.T @ (1 + extra)
            result.append(np.linalg.solve(a, b))
        return np.array(result)

    for _ in range(10):
        managers = update(matrix, items)
        items = update(matrix.T, managers)
    return managers, items


def fallback_tables(h, features, variant="binary"):
    matrix = (
        log_value_matrix(h) if variant == "log-value" else model.ownership_matrix(h)
    )
    if variant == "tf-idf":
        frequency = (matrix > 0).sum(axis=0)
        matrix = unit(matrix * (1 + np.log((1 + len(matrix)) / (1 + frequency))))
    trained = matrix.sum(axis=0) > 0
    x = matrix[:, trained]
    users, items = implicit_als(x) if variant == "als" else model.factors(x)
    taste, warm = unit(users), unit(items)
    empty = ~x.any(axis=1)
    taste[empty] = unit(taste[~empty].mean(axis=0, keepdims=True))
    predicted = model.ridge_directions(model.sic_kernel(features), trained, warm)
    return model.assemble(trained, taste, warm, predicted, reverse_breadth(h))


def paired_intervals(a, b, draws=2000):
    rng = np.random.default_rng(2025)
    output = []
    for i, (x, y) in enumerate(zip(a, b)):
        d = x.subtract(y).dropna()
        if i == 1:
            labels = sorted(
                set(d.index.get_level_values(0)) | set(d.index.get_level_values(1))
            )
            counts = rng.multinomial(
                len(labels), np.full(len(labels), 1 / len(labels)), draws
            )
            ix = {label: j for j, label in enumerate(labels)}
            left, right = zip(*[(ix[m], ix[n]) for m, n in d.index])
            weights = counts[:, left] * counts[:, right]
            draws_mean = (weights @ d.to_numpy()) / np.maximum(1, weights.sum(axis=1))
        else:
            draws_mean = rng.choice(
                d.to_numpy(), size=(draws, len(d)), replace=True
            ).mean(axis=1)
        output.append((d.mean(), *np.quantile(draws_mean, [0.025, 0.975])))
    return np.array(output)


def prospective_checks(external):
    from dataclasses import replace

    for day in ["2025-06-30", DECISION, "2025-11-17"]:
        h = model.read_history(BASE / "data", day)
        future = h.stocks.status.eq("ipo_2025H2") & (h.stocks.listing_date > day)
        f = model.public_features(
            h, external, day, listing_updates=h.stocks.index[future]
        )
        e = prepare()
        positions = set(np.flatnonzero(future))
        e = replace(
            e,
            listings=[r for r in e.listings if r[0] in positions],
            pairs=[r for r in e.pairs if r[0] in positions and r[1] in positions],
            warm_groups=[],
        )
        x = model.ownership_matrix(h)
        trained = x.sum(axis=0) > 0
        taste, warm, targets = model.taste_geometry(x[:, trained])
        appetite = model.ipo_appetite(h, external, day)
        for label, kernel in [
            ("SIC", model.sic_kernel(f)),
            ("SIC and BGE", model.filing_kernel(f, trained)),
        ]:
            cold = model.ridge_directions(kernel, trained, targets)
            stocks, managers = model.assemble(trained, taste, warm, cold, appetite)
            ipo, pairs, _ = e.score(unit(managers) @ unit(stocks).T)
            print(
                f"{day} {label}: Test 1 {ipo.mean():.6f} ({len(ipo)}), "
                f"Test 2 {pairs.mean():.6f} ({len(pairs)})."
            )


def main():
    e = prepare()
    h = model.read_history(BASE / "data", DECISION)
    external = pd.read_parquet(BASE / "external.parquet")
    features = model.public_features(h, external, DECISION)
    for variant in ["binary", "log-value", "tf-idf", "als"]:
        stocks, managers = fallback_tables(h, features, variant)
        report(variant, unit(managers) @ unit(stocks).T, e)
    x = model.ownership_matrix(h)
    trained = x.sum(axis=0) > 0
    taste, warm, targets = model.taste_geometry(x[:, trained])
    appetite = model.ipo_appetite(h, external, DECISION)
    industry = model.sic_kernel(features)
    hybrid = model.filing_kernel(features, trained)
    for name, kernel in [
        ("transfer and SIC", industry),
        ("transfer and BGE", 2 * hybrid - industry),
        ("transfer and SIC+BGE", hybrid),
    ]:
        pred = model.ridge_directions(kernel, trained, targets)
        stocks, managers = model.assemble(trained, taste, warm, pred, appetite)
        report(name, unit(managers) @ unit(stocks).T, e)
    prospective_checks(external)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
