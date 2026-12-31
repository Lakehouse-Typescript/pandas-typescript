"""Local differential checks. Input is a JSON array of deterministic test cases."""

import json
import sys

import numpy as np
import pandas as pd


def normalize(obj):
    if isinstance(obj, pd.DataFrame):
        return {
            "columns": list(obj.columns),
            "index": normalize(obj.index.tolist()),
            "values": normalize(obj.values.tolist()),
        }
    if isinstance(obj, pd.Series):
        return {
            "index": normalize(obj.index.tolist()),
            "values": normalize(obj.tolist()),
        }
    if isinstance(obj, (list, tuple)):
        return [normalize(x) for x in obj]
    if pd.isna(obj):
        return None
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def check(case):
    data = case["data"]
    df = pd.DataFrame(data)
    right = pd.DataFrame(case["right"])
    s = df["x"]
    t = df["y"]
    a = pd.Series(data["x"], index=data["k"])
    b = pd.Series(case["right"]["x"], index=case["right"]["k"])
    results = {}

    def save(name, x):
        results[name] = normalize(x)

    codes, uniques = pd.factorize(df["k"], sort=True)
    save("factorize", [codes.tolist(), uniques.tolist()])
    save("dummies", pd.get_dummies(df, columns=["k"]))
    save(
        "crosstab",
        pd.crosstab(df["k"], df["y"], normalize="index").rename(
            columns=lambda v: str(int(v))
        ),
    )
    dates = pd.to_datetime(
        [None if v is None else 1709164800000 + (v + 10) * 60000 for v in data["x"]],
        unit="ms",
        utc=True,
    )
    time_df = pd.DataFrame({"y": data["y"]}, index=dates)
    if dates.notna().any():
        for op in ["sum", "mean", "count", "first", "last", "min", "max", "median"]:
            result = getattr(time_df.resample("5min"), op)()
            result.index = result.index.as_unit("ms").astype("int64")
            save("resample" + op, result)
    for adjust in [True, False]:
        for ignore in [True, False]:
            save(
                "ewm" + str(int(adjust)) + str(int(ignore)),
                s.ewm(
                    alpha=0.35, adjust=adjust, ignore_na=ignore, min_periods=2
                ).mean(),
            )
    lhs = df.set_index("k")
    rhs = right.set_index("k")
    events = df.assign(time=np.arange(len(df)) // 2).astype({"k": "string"})
    changes = right.assign(time=np.arange(len(right)) // 3 * 2).astype({"k": "string"})
    for direction in ["backward", "forward", "nearest"]:
        for exact in [False, True]:
            for tolerance in [None, 1]:
                save(
                    f"asof{direction}{int(exact)}{tolerance or 'any'}",
                    pd.merge_asof(
                        events,
                        changes,
                        on="time",
                        by="k",
                        direction=direction,
                        allow_exact_matches=exact,
                        tolerance=tolerance,
                    ),
                )
    for how in ["inner", "left", "right", "outer"]:
        save("indexJoin" + how, lhs.join(rhs, how=how, rsuffix="_r"))
    save("frameAdd", lhs + rhs)
    save("frameMul", lhs * pd.Series({"x": 2, "y": 3}))
    save("transpose", df.T.rename(columns=str))
    save(
        "explode",
        pd.DataFrame(
            {
                "k": data["k"],
                "x": [
                    [x, y] if x is not None else []
                    for x, y in zip(data["x"], data["y"])
                ],
            }
        ).explode("x"),
    )
    save("add", a + b)
    save("subtract", a - b)
    save("corr", s.corr(t))
    save("cov", s.cov(t))
    save("describe", s.describe())
    save(
        "quantiles",
        [
            s.quantile(q, interpolation=mode)
            for mode in ["linear", "midpoint", "nearest", "higher", "lower"]
            for q in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
        ],
    )
    save("counts", s.value_counts(dropna=False))
    for op in [
        "cumsum",
        "cummax",
        "cummin",
        "cumprod",
        "diff",
        "ffill",
        "bfill",
        "interpolate",
    ]:
        save(op, getattr(s, op)())
    for method in ["average", "min", "max", "first", "dense"]:
        save("rank" + method, s.rank(method=method, pct=True, ascending=False))
    numeric = df[["x", "y"]]

    def save_frame_window(prefix, frame):
        save(prefix + "FrameVar", frame.var(ddof=0))
        save(prefix + "FrameStd", frame.std(ddof=0))
        save(prefix + "FrameP95", frame.quantile(0.95))

    for width, minimum, center in [
        (1, 1, False),
        (2, 0, True),
        (3, 2, False),
        (4, 1, True),
        (7, 4, True),
    ]:
        w = s.rolling(width, min_periods=minimum, center=center)
        for op in ["sum", "count", "mean", "min", "max", "var", "std", "median"]:
            save(f"rolling{width}{op}", getattr(w, op)())
        save(f"rolling{width}p95", w.quantile(0.95))
        save_frame_window(
            f"rolling{width}", numeric.rolling(width, min_periods=minimum, center=center)
        )
    for op in ["sum", "count", "mean", "min", "max", "var", "std", "median"]:
        save("expanding" + op, getattr(s.expanding(), op)())
    save("expandingp95", s.expanding().quantile(0.95))
    save_frame_window("expanding", numeric.expanding(2))
    for keep in ["first", "last", False]:
        save("dups" + str(keep).lower(), df.drop_duplicates(["k", "y"], keep=keep))
    save("sort", df.sort_values(["k", "x"], ascending=[True, False], kind="stable"))
    for op in ["nlargest", "nsmallest"]:
        save("series" + op, getattr(s, op)(3))
        save("frame" + op, getattr(df, op)(3, ["x", "y"]))
    save("dropna", df.dropna(subset=["x", "y"], how="all"))
    save("melt", df.melt(id_vars="k", ignore_index=False))
    for drop in [True, False]:
        for sort in [True, False]:
            g = df.groupby("k", sort=sort, dropna=drop)
            suffix = str(int(drop)) + str(int(sort))
            save(
                "group" + suffix,
                g.agg(
                    total=("x", "sum"),
                    avg=("y", "mean"),
                    med=("x", "median"),
                    distinct=("y", "nunique"),
                    first=("x", "first"),
                    last=("y", "last"),
                ).reset_index(),
            )
            save("transform" + suffix, g["x"].transform("mean"))
            save(
                "transformSorted" + suffix,
                g["x"].transform(lambda group: group.sort_values(kind="stable").cumsum()),
            )
            save("cumcount" + suffix, g.cumcount())
            save(
                "multi" + suffix,
                df.groupby(["k", "y"], sort=sort, dropna=drop).sum().reset_index(),
            )
    for how in ["inner", "left", "right", "outer", "cross", "left_anti", "right_anti"]:
        save(
            "join" + how,
            df.merge(
                right, on=None if how == "cross" else "k", how=how, indicator=True
            ),
        )
    for how in ["left_anti", "right_anti"]:
        save(
            "sorted" + how,
            df.merge(right, on="k", how=how, sort=True, indicator=True),
        )
    save("concat", pd.concat([df, right]))
    save(
        "pivot",
        df.pivot_table(
            index="k", columns="y", values="x", aggfunc="sum", fill_value=0
        ).rename(columns=lambda v: str(int(v))),
    )
    return results


print(
    json.dumps(
        {
            "version": pd.__version__,
            "results": [check(c) for c in json.load(sys.stdin)],
        },
        allow_nan=False,
    )
)
