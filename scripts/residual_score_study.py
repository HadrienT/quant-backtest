"""What the s-score of Avellaneda and Lee (2010) measures, on simulated residuals.

The residual of a stock is an Ornstein-Uhlenbeck process known exactly, without any
error on beta. The s-score is computed on the last 60 days as in their appendix, and
compared with the residual at the two ends of the window and with its next move
(ADR-026). Needs numpy only; a few seconds.

    python scripts/residual_score_study.py
"""

import numpy as np

PATHS, WINDOW, AHEAD, SLOWEST = 20_000, 60, 5, 30.0


def scores(returns):
    """The s-score of each row of residual returns; NaN for a model rejected."""
    x = np.cumsum(returns - returns.mean(axis=1, keepdims=True), axis=1)
    before, after = x[:, :-1], x[:, 1:]
    u = before - before.mean(axis=1, keepdims=True)
    v = after - after.mean(axis=1, keepdims=True)
    b = (u * v).sum(axis=1) / (u * u).sum(axis=1)
    mean = (after.mean(axis=1) - b * before.mean(axis=1)) / (1.0 - b)
    variance = ((v - b[:, None] * u) ** 2).sum(axis=1) / (WINDOW - 2)
    kept = (b > 0.0) & (b < np.exp(-1.0 / SLOWEST))
    score = np.full(len(b), np.nan)
    score[kept] = -mean[kept] / np.sqrt(variance[kept] / (1.0 - b[kept] ** 2))
    return score


def main():
    print(f"{PATHS} paths of {WINDOW} days, seed 1. Correlations of the s-score with")
    print("1/kappa  first day  last day  next move | last day with next move")
    for days in (5.0, 10.0, 20.0):
        rng = np.random.default_rng(1)
        b = np.exp(-1.0 / days)
        noise = rng.normal(size=(PATHS, WINDOW + AHEAD + 1))
        x = np.empty_like(noise)
        x[:, 0] = noise[:, 0] / np.sqrt(1.0 - b * b)
        for t in range(1, x.shape[1]):
            x[:, t] = b * x[:, t - 1] + noise[:, t]
        s = scores(np.diff(x[:, : WINDOW + 1], axis=1))
        kept = ~np.isnan(s)
        move = x[:, WINDOW + AHEAD] - x[:, WINDOW]

        def correlation(a, c):
            return np.corrcoef(a[kept], c[kept])[0, 1]

        print(
            f"{days:7.0f}  {correlation(s, x[:, 0]):9.2f}  {correlation(s, x[:, WINDOW]):8.2f}"
            f"  {correlation(s, move):9.2f} | {correlation(x[:, WINDOW], move):.2f}"
        )


if __name__ == "__main__":
    main()
