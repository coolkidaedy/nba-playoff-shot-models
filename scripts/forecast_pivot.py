import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from scripts.nested_selection import DEST, windows
from scripts.robustness import adjust, weights
from scripts.shot_selection import (
    BASELINE, CURRENT, N, OUT, PROCESSED, R, REGULAR, SEED, inputs, shares
)
from scripts.unsupervised import KEY, hosvd, profiles, trajectories

SAVE = OUT / "pivot"
ALPHAS = [.0001, .00025, .0005, .001, .002, .003, .005, .01]
DIMS = [2, 5, 10, 15, 20, 25, 30]
FINAL = 2023


def time_axis(games):
    ids, raw = trajectories(games)
    first = games.merge(ids[KEY], on=KEY).query("game_number <= 4")
    first = first.sort_values(KEY + ["game_number"])
    venue = np.where(first.current_neutral_site, 0,
                     np.where(first.current_defending_home_court, .5, -.5)).reshape(-1, 4)
    residual, _ = adjust(raw, venue)
    axis = hosvd(residual)[1][:, 0]
    return axis if axis[:2].sum() >= 0 else -axis


def lag_similarity(numbers, axis):
    n = np.asarray(numbers, dtype=int)
    return np.array([axis[g-1] * axis[g-2] if 2 <= g <= 4 else 0 for g in n])


def representations(games, x, h, matchup, year, audit):
    g = games.loc[games.season_start < year]
    axis = time_axis(g)
    normal = StandardScaler().fit(g[R].values)
    km = KMeans(n_clusters=2, n_init=30, random_state=SEED).fit(normal.transform(g[R].values))
    centers = normal.inverse_transform(km.cluster_centers_)
    order = centers[:, R.index("midrange")].argsort()
    distances = np.column_stack([km.transform(normal.transform(x[c].values))[:, order]
                                 for c in [CURRENT, h]])
    lag = lag_similarity(x.next_game_number, axis)[:, None]
    gap = x[CURRENT].values - matchup
    audit.append(dict(year=year, last_profile_season=int(g.season_start.max()),
                      profiles=len(g), axis=axis.tolist(), centers=centers[order].tolist()))
    return distances, gap * lag


def candidates(x, y, league, h, games, t, v, year, audit):
    rows = pd.Index(t).append(pd.Index(v))
    n = len(t)
    z = x.loc[rows, REGULAR + BASELINE + CURRENT + h]
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), [k for k in z if k != "round"]),
        ("round", OneHotEncoder(handle_unknown="ignore"), ["round"])
    ], verbose_feature_names_out=False)
    prep.fit(z.iloc[:n])
    a = prep.transform(z)
    names = prep.get_feature_names_out()
    target = y.loc[t].values
    season = z[REGULAR[:5]].values
    defense = z[REGULAR[5:]].values - league[x.index.get_indexer(rows)]
    matchup = shares(season + defense)
    dist, time = representations(games, z, h, matchup, year, audit)
    pc = PCA(svd_solver="full").fit(a[:n])
    scores = pc.transform(a)
    audit[-1]["variance"] = pc.explained_variance_ratio_.cumsum().tolist()
    audit[-1]["features"] = names.tolist()
    audit[-1]["loadings"] = pc.components_.tolist()
    for k in [0] + DIMS:
        b = scores[:, :k] if k else a
        fit = LinearRegression().fit(b[:n], target)
        yield "pcr" if k else "ols", k, shares(fit.predict(b)), None
    for model, extra in [("lasso", None), ("cluster_lasso", dist), ("tensor_lasso", time),
                         ("combined_lasso", np.column_stack([dist, time]))]:
        b = a if extra is None else np.column_stack([a, StandardScaler().fit(extra[:n]).transform(extra)])
        for alpha in ALPHAS:
            fit = Lasso(alpha=alpha, max_iter=250000).fit(b[:n], target)
            coef = pd.DataFrame(fit.coef_.T, columns=R, index=names) if model == "lasso" else None
            yield model, alpha, shares(fit.predict(b)), coef
    recent = z[h].values - matchup
    latest = z[CURRENT].values - matchup
    stage = z.next_game_number.eq(2).values[:, None]
    base = [recent, latest, defense, season - league[x.index.get_indexer(rows)], recent * stage]
    for key, terms in [("regional_ols", base), ("regional_tensor_ols", base + [time])]:
        residual = target - matchup[:n]
        design = np.stack(terms, axis=2)
        slopes = np.array([np.linalg.lstsq(design[:n, j], residual[:, j], rcond=None)[0]
                           for j in range(len(R))])
        forecast = matchup + np.einsum("ijk,jk->ij", design, slopes)
        yield key, 0, shares(forecast), None
    style = (dist[:, 2] - dist[:, 3])[:, None]
    fixed = lag_similarity(z.next_game_number, np.array([.5, .5, -.5, -.5]))[:, None]
    for model, features in [("pooled", base), ("fixed_stage", base + [latest * fixed]),
                            ("pooled_ols", base), ("tensor_ols", base + [time]), ("pooled_cluster", base + [recent * style]),
                            ("pooled_tensor", base + [time]),
                            ("pooled_both", base + [recent * style, time])]:
        matrix = np.column_stack([f.ravel() for f in features])
        scale = StandardScaler(with_mean=False).fit(matrix[:target.size])
        b = scale.transform(matrix)
        for penalty in ([0] if model.endswith("_ols") else [1, 10, 100, 300, 1000, 3000, 10000]):
            fit = Ridge(alpha=penalty, fit_intercept=False) if penalty else LinearRegression(fit_intercept=False)
            fit.fit(b[:target.size], (target - matchup[:n]).ravel())
            audit[-1].setdefault("pooled_slopes", {}).setdefault(model, {})[str(penalty)] = (fit.coef_ / scale.scale_).tolist()
            yield model, penalty, shares(matchup + fit.predict(b).reshape(matchup.shape)), None


def select(scores, year):
    old = pd.DataFrame(scores)
    old = old[old.year < year]
    if set(old.year) != set(range(2016, year)):
        raise ValueError("Missing inner season")
    totals = old.groupby(["model", "setting"], sort=False)[["loss", "count"]].sum()
    totals["inner_mae"] = totals.loss / totals["count"]
    best = totals.reset_index().sort_values("inner_mae", kind="stable").drop_duplicates("model")
    return best.set_index("model").setting.to_dict()


def run():
    SAVE.mkdir(parents=True, exist_ok=True)
    games = profiles(pd.read_parquet(PROCESSED / "playoff_team_games_with_context.parquet",
                                    filters=[("season_start", "<=", 2022)]))
    meta, x, y, league, h = inputs()
    scores, predictions, chosen, coefs, audit = [], [], [], [], []
    schedule = list(windows(meta))
    controls = {"regional_ols", "regional_tensor_ols", "pooled_ols", "tensor_ols", "fixed_stage"}
    for year in range(2016, FINAL + 1):
        if year == FINAL:
            settings = select(scores, year)
            validation = pd.concat(predictions).groupby("model").mae.mean()
            plan = dict(settings=settings, lowest_new_validation=validation.drop(list(controls)).idxmin(), posthoc_controls=sorted(controls),
                        status="Exploratory reuse of previously inspected test seasons")
            (SAVE / "plan.json").write_text(json.dumps(plan, indent=2))
            meta, x, y, league, h = inputs(include_test=True)
            t, v = meta.index[meta.split == "development"], meta.index[meta.split == "test"]
        else:
            _, t, v = schedule[year-2016]
            settings = select(scores, year) if year >= 2018 else {}
        assert meta.loc[t].season_start.max() < year == meta.loc[v].season_start.min()
        assert meta.loc[t].next_game_date.max() < meta.loc[v].game_date.min()
        assert not set(meta.loc[t].series_id) & set(meta.loc[v].series_id)
        for model, setting, pred, coef in candidates(x, y, league, h, games, t, v, year, audit):
            selected = settings.get(model) == setting
            if year == FINAL and not selected:
                continue
            errors = 100 * np.abs(pred[len(t):] - y.loc[v].values).mean(axis=1)
            if year != FINAL:
                scores.append(dict(year=year, model=model, setting=setting, loss=errors.sum(), count=len(v)))
            if not selected:
                continue
            chosen.append(dict(year=year, model=model, setting=setting, train_n=len(t),
                               train_mae=100 * np.abs(pred[:len(t)] - y.loc[t].values).mean()))
            frame = meta.loc[v, ["series_id", "season_start"]].rename(columns={"season_start":"fold"})
            frame["model"], frame["mae"] = model, errors
            frame[["pred_" + r for r in R]] = pred[len(t):]
            predictions.append(frame.reset_index())
            if coef is not None:
                coefs.append(coef.rename_axis("feature").reset_index().assign(year=year, alpha=setting))
    pd.DataFrame(scores).to_csv(SAVE / "search.csv", index=False)
    pd.DataFrame(chosen).to_csv(SAVE / "settings.csv", index=False)
    (SAVE / "representations.json").write_text(json.dumps(audit, indent=2))
    coefficients = pd.concat(coefs)
    coefficients.to_csv(SAVE / "coefficients.csv", index=False)
    active = coefficients[R].abs().gt(1e-10)
    active["any_target"] = active.any(axis=1)
    active["feature"] = coefficients.feature
    counts = active[coefficients.year < FINAL].groupby("feature").sum()
    counts["final_active_targets"] = active[coefficients.year == FINAL].set_index("feature")[R].sum(axis=1)
    counts.sort_values("any_target", ascending=False).to_csv(SAVE / "frequency.csv")
    records = pd.concat(predictions, ignore_index=True)
    records.to_csv(SAVE / "predictions.csv", index=False)
    summarize(records)


def summarize(records):
    summary = {}
    intervals = []
    for name, path, expected in [("validation", DEST, 684), ("test", OUT / "final", 272)]:
        part = records[(records.fold < FINAL) == (name == "validation")]
        e = part.pivot(index=["row_id", "fold", "series_id"], columns="model", values="mae")
        ref = pd.read_csv(path / "predictions.csv", dtype={"series_id":str})
        old = ref.pivot(index="row_id", columns="model", values="mae")
        assert len(e) == expected and set(e.index.get_level_values(0)) == set(old.index)
        e = e.join(old[["ridge","forest","boosting","matchup","stage_nested","lasso","matchup_nested"]],
                   on="row_id", suffixes=("", "_saved"))
        np.testing.assert_allclose(e.lasso, e.pop("lasso_saved"), atol=1e-8)
        assert not e.isna().any().any()
        summary[name] = e.mean()
        e.groupby(level="fold").mean().T.to_csv(SAVE / f"{name}_seasons.csv")
        draws = weights(e.reset_index(), N, np.random.default_rng(SEED))
        draws = draws / draws.sum(axis=1, keepdims=True)
        for baseline in ["ols", "lasso", "pooled", "stage_nested", "fixed_stage", "tensor_ols", "pooled_ols", "regional_ols", "regional_tensor_ols"]:
            delta = e[baseline].values[:, None] - e.values
            low, high = np.quantile(draws @ delta, [.025, .975], axis=0)
            for model, gain, lo, hi in zip(e, delta.mean(axis=0), low, high):
                intervals.append(dict(split=name, reference=baseline, model=model, gain=gain,
                                      relative_pct=100*gain/e[baseline].mean(), lower=lo, upper=hi))
    training = pd.read_csv(SAVE / "settings.csv").query("year == 2023").set_index("model").train_mae
    saved = pd.read_csv(OUT / "final/training_errors.csv", index_col="model")
    summary["train"] = training.combine_first(saved.train)
    table = pd.DataFrame(summary).loc[summary["validation"].index].sort_values("validation")
    assert not table.isna().any().any()
    table.to_csv(SAVE / "comparison.csv")
    pd.DataFrame(intervals).to_csv(SAVE / "intervals.csv", index=False)
    print(table.round(5))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
