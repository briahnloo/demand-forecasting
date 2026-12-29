"""
Run every lab experiment across several seeds and write the results.

Each experiment runs in two markets. In the "matched" market demand works the
way the models assume. In the "mismatched" one it doesn't: products peak off
their category's season and popularity wanders. The gap between the two is a
rough guide to how much of a result depends on friendly data.

Writes docs/lab_results.md and docs/lab_results.json. Takes about five minutes.

Usage:
    python -m lab.run
    python -m lab.run --seeds 1 2 --drift-runs 10
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from lab import drift, promo, structure
from lab.forecast import PooledForecaster, SeasonalNaive, TrailingMean
from lab.reorder import Costs, forecast_policy, perfect_policy, play
from lab.simulator import Market, Scenario, buyer_rule

DOCS = Path(__file__).resolve().parents[1] / "docs"
BUYER = 1.3
MARKETS = {"matched": False, "mismatched": True}


def market(seed, **kw):
    return Market(Scenario(seed=seed, **{"buyer_multiplier": BUYER, **kw}))


def stockouts(seeds):
    """How much demand each treatment of sold-out weeks finds, as stock gets tighter."""
    rows = []
    for name, mismatch in MARKETS.items():
        for mult in (1.0, 1.1, 1.3, 1.6):
            per = []
            for s in seeds:
                m = market(s, mismatch=mismatch, buyer_multiplier=mult).play_history()
                obs = m.observed()
                truth, sold = m.demand[:, :m.week].sum(), obs.sales.sum()
                r = {"sold_out": obs.sold_out.sum() / obs.active.sum()}
                for how in ("trust", "skip", "recover"):
                    r[how] = structure.fit(obs, how).demand.sum() / truth - 1
                r["recovered_share"] = (r["recover"] + 1 - sold / truth) / (1 - sold / truth)
                per.append(r)
            rows.append({"market": name, "buyer_multiplier": mult, **_mean(per)})
    return rows


def forecasts(seeds):
    """Three-week forecasts over the live half-year, scored on true demand and on raw sales."""
    rows = []
    for name, mismatch in MARKETS.items():
        per = {}
        for s in seeds:
            m = market(s, mismatch=mismatch).play_history()
            models = {"Trailing 8-week mean": TrailingMean(), "Same week last year": SeasonalNaive(),
                      "Pooled LightGBM on raw sales": PooledForecaster(recover=False),
                      "Pooled LightGBM on recovered demand": PooledForecaster()}
            for model in models.values():
                model.fit(m.observed())
            total, sum_sales = 0.0, 0.0
            miss = {k: np.zeros(3) for k in [*models, "Perfect knowledge"]}
            future = copy.deepcopy(m).play_all().sales
            while m.week + 3 <= m.sales.shape[1]:
                w = slice(m.week, m.week + 3)
                want, sold, obs = m.demand[:, w], future[:, w], m.observed()
                for k in miss:
                    f = m.expected[:, w] if k == "Perfect knowledge" else models[k].predict(obs)
                    miss[k] += [np.abs(f - want).sum(), (f - want).sum(), np.abs(f - sold).sum()]
                total, sum_sales = total + want.sum(), sum_sales + sold.sum()
                m.play_week(buyer_rule)
            for k, v in miss.items():
                per.setdefault(k, []).append({"wape_demand": v[0] / total, "bias": v[1] / total,
                                              "wape_sales": v[2] / sum_sales})
        rows += [{"market": name, "model": k, **_mean(v)} for k, v in per.items()]
    return rows


def reorders(seeds):
    """Cost of half a year of weekly orders under each policy and three holding costs."""
    rows = []
    for name, mismatch in MARKETS.items():
        per = {}
        for s in seeds:
            m = market(s, mismatch=mismatch).play_history()
            raw = PooledForecaster(recover=False).fit(m.observed())
            fixed = PooledForecaster().fit(m.observed())
            for holding in (0.01, 0.02, 0.04):
                c = Costs(holding=holding)
                for k, policy in {"Original buyer rule": buyer_rule,
                                  "LightGBM on raw sales": forecast_policy(raw, c),
                                  "LightGBM on recovered demand": forecast_policy(fixed, c),
                                  "Perfect knowledge": perfect_policy(m, c)}.items():
                    per.setdefault((holding, k), []).append(play(m, policy, c))
        rows += [{"market": name, "holding": h, "policy": k, **_mean(v),
                  "cost_by_seed": [round(x["cost"]) for x in v]} for (h, k), v in per.items()]
    return rows


def promotions(seeds):
    rows = []
    for name, mismatch in MARKETS.items():
        per = {}
        for s in seeds:
            aimed = market(s, mismatch=mismatch).play_history()
            fair = market(s, mismatch=mismatch, promo_target="random").play_history()
            a, f = aimed.observed(), fair.observed()
            ta, tf = promo.true_lift(aimed), promo.true_lift(fair)
            for k, v, t in [("Promoted weeks vs. all others", promo.raw_ratio(a), ta),
                            ("Promoted week vs. the four before", promo.before_after(a), ta),
                            ("Adjusted for product and season", promo.adjusted(a, "trust"), ta),
                            ("Adjusted, plus sold-out weeks", promo.adjusted(a, "recover"), ta),
                            ("Random promotions, simple comparison", promo.raw_ratio(f), tf),
                            ("Random promotions, plus sold-out weeks", promo.adjusted(f, "recover"), tf)]:
                per.setdefault(k, []).append({"estimate": v, "truth": t, "abs_error": abs(v - t)})
        rows += [{"market": name, "method": k, **_mean(v)} for k, v in per.items()]
    return rows


def product_tests(seeds):
    rows = []
    for weeks in (1, 2, 4, 8):
        per = [promo.product_test(market(s).play_history().observed(), weeks, draws=1000, seed=s) for s in seeds]
        rows.append({"weeks": weeks, **{f"{k}_{m}": float(np.mean([p[k][m] for p in per]))
                                        for k in ("plain", "cuped") for m in ("power", "false_alarm")}})
    return rows


def drift_runs(n):
    """Set thresholds on n quiet markets, check them on n more, then plant three kinds of break."""
    shock_week = 6

    def stats(first, **kw):
        return [drift.statistics(market(first + i, products=300, **kw).play_all()) for i in range(n)]

    calm, fresh = stats(1000), stats(2000)
    limit = {k: float(np.quantile([c[k].max() for c in calm], 0.9)) for k in calm[0]}
    rows = [{"break": "none", "detector": k, "false_alarm_rate": float(np.mean([c[k].max() > limit[k] for c in fresh]))}
            for k in limit]
    for kind, label in [("drop", "One category falls 25% overnight"), ("fade", "One category fades 3% a week"),
                        ("lost_feed", "20% of sales records go missing")]:
        runs = stats(3000, shock=kind, shock_week=shock_week)
        for k in limit:
            found = [drift.weeks_to_detect(r[k], limit[k], shock_week) for r in runs]
            seen = [f for f in found if f is not None]
            rows.append({"break": label, "detector": k, "caught": len(seen) / n,
                         "median_weeks": float(np.median(seen)) if seen else None})
    return rows


def _mean(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def report(r, seeds, n):
    def pct(v, sign=False):
        return f"{v:+.1%}" if sign else f"{v:.1%}"

    out = ["# Lab results", "",
           "All of this is simulated. The data was generated by code in this repo, so these numbers show how the "
           "models compare in a made-up market, and real results could be quite different.", "",
           f"Averages over seeds {', '.join(map(str, seeds))}, 600 products each. "
           "Regenerate with `python -m lab.run`.", "",
           "## Demand hidden by stockouts", "",
           "Error in total estimated demand under three treatments of sold-out weeks.", "",
           "| Market | Weeks sold out | Trust sales | Skip sold-out weeks | Recover demand | Hidden demand recovered |",
           "|---|---|---|---|---|---|"]
    out += [f"| {x['market']} | {pct(x['sold_out'])} | {pct(x['trust'], 1)} | {pct(x['skip'], 1)} | "
            f"{pct(x['recover'], 1)} | {x['recovered_share']:.0%} |" for x in r["stockouts"]]
    out += ["", "## Three-week forecasts", "",
            "The last column scores the same forecasts against sales, which is all a real store could do.", "",
            "| Market | Model | Error vs. true demand | Bias | Error vs. sales |", "|---|---|---|---|---|"]
    out += [f"| {x['market']} | {x['model']} | {pct(x['wape_demand'])} | {pct(x['bias'], 1)} | "
            f"{pct(x['wape_sales'])} |" for x in r["forecasts"]]
    out += ["", "## Reorder cost", "",
            "Lost margin (50% of price per missed sale) plus holding cost, over 22 charged weeks.", "",
            "| Market | Weekly holding cost | Policy | Total cost | Lost margin | Holding | Demand not met |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| {x['market']} | {x['holding']:.0%} of price | {x['policy']} | ${x['cost']:,.0f} | "
            f"${x['lost_margin']:,.0f} | ${x['holding_cost']:,.0f} | {pct(x['unmet_share'])} |"
            for x in r["reorders"]]
    out += ["", "## Promotion lift", "",
            "| Market | Method | Estimate | Truth | Average miss |", "|---|---|---|---|---|"]
    out += [f"| {x['market']} | {x['method']} | {x['estimate']:.2f}x | {x['truth']:.2f}x | {x['abs_error']:.2f} |"
            for x in r["promotions"]]
    out += ["", "## Sizing a promotion test", "",
            "Chance of detecting a 15% lift when half the products are discounted, at a 5% false alarm level.", "",
            "| Test length | Simple comparison | With CUPED | False alarms, simple | False alarms, CUPED |",
            "|---|---|---|---|---|"]
    out += [f"| {x['weeks']} week{'s' if x['weeks'] > 1 else ''} | {x['plain_power']:.0%} | {x['cuped_power']:.0%} | "
            f"{pct(x['plain_false_alarm'])} | {pct(x['cuped_false_alarm'])} |" for x in r["product_tests"]]
    out += ["", "## Noticing that something broke", "",
            f"{n} simulated markets per row, 300 products each, with the break planted six weeks after go-live and "
            "20 weeks left to notice it. Thresholds allow a false alarm in about one quiet half-year in ten.", "",
            "| What broke | Detector | Caught | Median weeks to notice |", "|---|---|---|---|"]
    for x in r["drift"]:
        if x["break"] == "none":
            out.append(f"| Nothing (false alarms) | {x['detector']} | {x['false_alarm_rate']:.0%} | |")
        else:
            wk = "" if x["median_weeks"] is None else f"{x['median_weeks']:g}"
            out.append(f"| {x['break']} | {x['detector']} | {x['caught']:.0%} | {wk} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--drift-runs", type=int, default=60)
    ap.add_argument("--out", type=Path, default=DOCS)
    args = ap.parse_args()
    results = {}
    for name, job in [("stockouts", lambda: stockouts(args.seeds)), ("forecasts", lambda: forecasts(args.seeds)),
                      ("reorders", lambda: reorders(args.seeds)), ("promotions", lambda: promotions(args.seeds)),
                      ("product_tests", lambda: product_tests(args.seeds)),
                      ("drift", lambda: drift_runs(args.drift_runs))]:
        print(f"{name}...", flush=True)
        results[name] = job()
    args.out.mkdir(exist_ok=True)
    (args.out / "lab_results.json").write_text(json.dumps(results, indent=1) + "\n")
    text = report(results, args.seeds, args.drift_runs)
    (args.out / "lab_results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
