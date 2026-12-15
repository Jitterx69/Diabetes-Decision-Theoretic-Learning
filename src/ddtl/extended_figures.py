"""Figures from versioned run artifacts. Export each plotted coordinate with its source."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from statistical_inference.metrics import cp

from .development import GROUPS
from .figures import save
from .io import write


def extended(out, runs):
    sources = {}

    def emit(num, data, fig, caption, kind, experiment, inputs):
        path = out / f"figure{num:02}.csv"
        data.to_csv(path, index=False)
        save(out, num, fig, path, caption, kind, experiment)
        sources[str(num)] = [str(p) for p in inputs]

    empirical = "Newly computed empirical result"
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.16, 1.9))
    ax.axis("off")
    labels = [
        "Development\ntraining and tuning",
        "Calibration\nselection",
        "Policy sample\nconditional CDFs",
        "Confidence bands\nand minimax cut",
        "Frozen policy\nheld-out evaluation",
    ]
    for i, text in enumerate(labels):
        x = (i + 0.5) / len(labels)
        ax.text(
            x,
            0.5,
            text,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8,
            bbox={"boxstyle": "round,pad=.6", "facecolor": "#e4eff6", "edgecolor": "#37658b"},
        )
        if i < len(labels) - 1:
            ax.annotate(
                "",
                xy=(x + 0.121, 0.5),
                xytext=(x + 0.080, 0.5),
                xycoords="axes fraction",
                arrowprops={"arrowstyle": "->"},
            )
    emit(
        1,
        pd.DataFrame({"stage": range(1, 6), "operation": [x.replace("\n", " ") for x in labels]}),
        fig,
        "Independent analytical partitions and the threshold selection procedure.",
        "Analytical mathematical result",
        "E03–E08",
        [],
    )
    if "historical" in runs:
        path = runs["historical"] / "test_scores.parquet"
        d = pd.read_parquet(path)
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
        rows = []
        for name in ("lr", "tree", "rf", "xgb", "lgb", "mlp", "stack"):
            if name not in d:
                continue
            fp, tp, _ = roc_curve(d.y, d[name])
            pr, rec, _ = precision_recall_curve(d.y, d[name])
            for ax, x, y, tag in [(axes[0], fp, tp, "ROC"), (axes[1], rec, pr, "PR")]:
                ax.plot(x, y, lw=0.8, label=name)
                rows.append(pd.DataFrame({"model": name, "curve": tag, "x": x, "y": y}))
        axes[0].set(xlabel="False positive rate", ylabel="Sensitivity")
        axes[1].set(xlabel="Recall", ylabel="Precision")
        axes[1].legend(fontsize=6, frameon=False)
        emit(
            7,
            pd.concat(rows),
            fig,
            "Historical held-out discrimination using the recorded binary response.",
            empirical,
            "E01",
            [path],
        )
    if "train" in runs:
        path = runs["train"] / "xgb_policy.parquet"
        d = pd.read_parquet(path)
        rows = []
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
        for h in ["all", *GROUPS]:
            fr = d if h == "all" else d[d.group == h]
            cats = pd.cut(fr.score, np.linspace(0, 1, 11), include_lowest=True)
            pts = (
                fr.groupby(cats, observed=True)
                .agg(prob=("score", "mean"), observed=("combined", "mean"), n=("score", "size"))
                .reset_index(drop=True)
            )
            pts["group"] = h
            rows.append(pts)
            axes[0].plot(pts.prob, pts.observed, ".-", label=h, lw=0.8)
            axes[1].plot(pts.prob, pts.n / len(fr), ".-", label=h, lw=0.8)
        axes[0].plot([0, 1], [0, 1], ":", color="gray")
        axes[0].set(xlabel="Mean score", ylabel="Observed recorded prevalence")
        axes[1].set(xlabel="Mean score in bin", ylabel="Fraction of group")
        axes[1].legend(frameon=False, fontsize=6)
        emit(
            8,
            pd.concat(rows),
            fig,
            "Reliability and score-bin mass on the policy partition. Bins have width 0.1.",
            empirical,
            "E04",
            [path],
        )
    if "optimize" in runs:
        pth = runs["optimize"]
        path = pth / "conditional.npz"
        z = np.load(path)
        spec = json.loads((pth / "policy.json").read_text())
        rows = []
        fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.8), sharex=True, sharey=True)
        for e in range(z["n"].shape[0]):
            for g in range(len(GROUPS)):
                ax = axes[e, g]
                df = pd.DataFrame({"threshold": z["grid"], "domain": [2015, 2019][e], "group": GROUPS[g]})
                for name, color in [("se", "#0072B2"), ("sp", "#D55E00")]:
                    for key in (name, name + "_lo", name + "_hi"):
                        df[key] = z[key][e, g]
                    ax.step(df.threshold, df[name], where="pre", color=color, lw=0.8)
                    ax.fill_between(
                        df.threshold, df[name + "_lo"], df[name + "_hi"], step="pre", color=color, alpha=0.18
                    )
                    floor = spec["requirements"]["a" if name == "se" else "b"]
                    df[name + "_floor"] = floor
                    ax.axhline(floor, color=color, lw=0.5, ls=":")
                if spec["thresholds"] is not None:
                    df["selected"] = spec["thresholds"][g]
                    ax.axvline(df.selected.iloc[0], color="black", lw=0.6)
                ax.set_title(f"{[2015, 2019][e]}, {GROUPS[g]}", fontsize=8)
                if e == 1:
                    ax.set_xlabel("Threshold")
                if g == 0:
                    ax.set_ylabel("Rate")
                rows.append(df)
        emit(
            9,
            pd.concat(rows),
            fig,
            "Sensitivity (blue) and specificity (orange) on the policy partition with working-model DKW bands, floors and selected thresholds.",
            empirical,
            "E05",
            [path, pth / "policy.json"],
        )
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        bounds = pd.DataFrame([{"bound": k, "objective": spec[k]["objective"]} for k in ("lower", "upper")])
        ax.bar(bounds.bound, bounds.objective, color=["#0072B2", "#D55E00"])
        ax.set_ylabel("Regularized minimax objective")
        emit(
            14,
            bounds,
            fig,
            "Empirical objective enclosure conditional on the simultaneous coverage event under the independent-sampling working model.",
            empirical,
            "E05",
            [pth / "policy.json"],
        )
    if "ablation" in runs:
        path = runs["ablation"] / "baseline_expected.csv"
        d = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(3.5, 3))
        coords = (
            d.groupby("policy")
            .agg(
                min_se=("expected_se", "min"),
                min_sp=("expected_sp", "min"),
                disparity=("expected_se", lambda x: x.max() - x.min()),
            )
            .reset_index()
        )
        points = ax.scatter(coords.min_sp, coords.min_se, c=coords.disparity, cmap="viridis")
        fig.colorbar(points, ax=ax, label="Sensitivity disparity")
        ax.set(xlabel="Minimum group specificity", ylabel="Minimum group sensitivity")
        emit(
            10,
            coords,
            fig,
            "Operating points for the evaluated baselines. Colour indicates sensitivity disparity. Points describe this policy set only.",
            empirical,
            "E05/E09",
            [path],
        )
        path = runs["ablation"] / "ablations.csv"
        d = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(7.16, 3.1))
        idx = np.arange(len(d))
        ok = d.status == "optimal"
        ax.scatter(d.objective[ok], idx[ok], color="#0072B2")
        for i in idx[~ok]:
            ax.text(0.03, i, str(d.status.iloc[i]), transform=ax.get_yaxis_transform(), va="center")
        ax.set_yticks(idx, d.policy)
        ax.set_xlabel("Regularized objective under each ablation")
        emit(
            16,
            d,
            fig,
            "Policy-estimation ablations. Each objective uses the constraints and coefficients of its own configuration.",
            empirical,
            "E09",
            [path],
        )
    if "internal" in runs:
        path = runs["internal"] / "decisions.parquet"
        if path.exists():
            d = pd.read_parquet(path)
            rows = []
            for h, fr in d.groupby("group", observed=True):
                for policy in ["proposed", "matched"]:
                    pos = fr[fr.combined == 1][policy]
                    lo, hi = cp(int(pos.sum()), len(pos), 0.025 / 6)
                    rows.append(
                        {
                            "group": h,
                            "policy": policy,
                            "sensitivity": pos.mean(),
                            "lower": lo,
                            "upper": hi,
                            "n": len(pos),
                        }
                    )
            pts = pd.DataFrame(rows)
            fig, ax = plt.subplots(figsize=(3.5, 2.6))
            for i, (label, f) in enumerate(pts.groupby("policy")):
                ax.errorbar(
                    np.arange(3) + i * 0.12,
                    f.sensitivity,
                    yerr=[f.sensitivity - f.lower, f.upper - f.sensitivity],
                    fmt="o",
                    label=label,
                )
            ax.set_xticks(np.arange(3) + 0.06, GROUPS)
            ax.set_ylabel("Held-out sensitivity")
            ax.legend(frameon=False)
            emit(
                11,
                pts,
                fig,
                "Internal subgroup sensitivities with simultaneous Clopper–Pearson intervals from the allocated sensitivity error budget.",
                empirical,
                "E08",
                [path],
            )
    if "external" in runs:
        path = runs["external"] / "heldout_performance.csv"
        if path.exists():
            d = pd.read_csv(path)
            fig, ax = plt.subplots(figsize=(3.5, 2.6))
            for name, fr in d.groupby("policy"):
                ax.plot(fr.group, fr.sensitivity, "o-", label=name)
            ax.set_ylabel("2023 held-out sensitivity")
            ax.legend(frameon=False)
            emit(
                15,
                d,
                fig,
                "Frozen policies evaluated on the 2023 survey sample. Estimates are unweighted.",
                empirical,
                "E08",
                [path],
            )
    if "monte-carlo" in runs:
        path = runs["monte-carlo"] / "simulation_summary.csv"
        d = pd.read_csv(path)
        d = d[
            (d.scenario == "principal")
            & (d.alpha == 0.05)
            & d.event.isin(["grid_coverage", "false_positive", "successful_certification", "indeterminate"])
        ]
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        for name, fr in d.groupby("event"):
            ax.plot(fr.n, fr.frequency, ".-", label=name.replace("_", " "))
            ax.fill_between(fr.n, fr.ci_lower, fr.ci_upper, alpha=0.15)
        ax.set(xscale="log", xlabel="Conditional sample size", ylabel="Event frequency")
        ax.legend(frameon=False, fontsize=6)
        emit(
            12,
            d,
            fig,
            "Principal beta-law simulation at nominal failure probability 0.05. Bands give pointwise exact binomial intervals for event frequencies.",
            "Monte Carlo simulation result",
            "E06",
            [path],
        )
    if "benchmark" in runs:
        path = runs["benchmark"] / "benchmark_trials.csv"
        trials = pd.read_csv(path)
        d = (
            trials.query("status=='optimal' and E==1 and G==2")
            .groupby(["solver", "K"], as_index=False)
            .agg(
                seconds=("seconds", "median"),
                process_peak_rss_kib=("process_peak_rss_kib", "max"),
                nodes=("max_nodes", "max"),
                hard_arcs=("max_hard_arcs", "max"),
            )
        )
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65))
        for sol, fr in d.groupby("solver"):
            axes[0].plot(fr.K, fr.seconds, ".-", label=sol)
            axes[1].plot(fr.K, fr.process_peak_rss_kib / 1024, ".-", label=sol)
        axes[0].set(xscale="log", yscale="log", xlabel="Threshold count", ylabel="Median seconds")
        axes[0].legend(frameon=False, fontsize=6)
        axes[1].set(xscale="log", xlabel="Threshold count", ylabel="Process peak RSS (MiB)")
        cut = d[d.solver == "cut"]
        axes[2].plot(cut.K, cut.nodes, ".-", label="Nodes")
        axes[2].plot(cut.K, cut.hard_arcs, ".-", label="Hard arcs")
        axes[2].set(xscale="log", xlabel="Threshold count", ylabel="Largest closure graph")
        axes[2].legend(frameon=False, fontsize=6)
        emit(
            13,
            d,
            fig,
            "Completed one-domain two-group benchmarks. RSS is the process-lifetime high-water mark and includes earlier allocations. Counts refer to the largest solved closure subproblem.",
            "Synthetic numerical result",
            "E07",
            [path],
        )
    if "explain" in runs and "reliance" in runs:
        path = runs["explain"] / "importance.csv"
        margin_path = runs["reliance"] / "decision_margins.csv"
        stability_path = runs["explain"] / "stability.csv"
        d = pd.read_csv(path).nlargest(7, "mean_abs_shap").sort_values("mean_abs_shap")
        margins = pd.read_csv(margin_path)
        rank = pd.read_csv(stability_path)
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6))
        axes[0].barh(d.feature, d.mean_abs_shap, color="#0072B2")
        axes[0].set_xlabel("Mean |SHAP| (log odds)")
        axes[1].barh(d.feature, d.permutation, color="#D55E00")
        axes[1].tick_params(axis="y", labelleft=False)
        axes[1].set_xlabel("Mean loss in AP")
        axes[1].set_title(f"Rank correlation {rank.spearman.iloc[0]:.3f}", fontsize=8)
        for y, f in margins.groupby("year"):
            axes[2].plot(f.group, f.disagreement_mass, "o-", label=str(y))
        axes[2].set(xlabel="Age group", ylabel="Decision disagreement")
        axes[2].legend(frameon=False, fontsize=7)
        source = pd.concat(
            [
                d.assign(panel="historical importance"),
                margins.assign(panel="internal margin"),
                rank.assign(panel="rank stability"),
            ],
            ignore_index=True,
        )
        emit(
            17,
            source,
            fig,
            "Historical attribution and permutation importance for seven leading features. The right panel shows the held-out fraction whose decision changes between group and matched thresholds.",
            empirical,
            "E10",
            [path, margin_path, stability_path],
        )
    if "comorbidity" in runs:
        path = runs["comorbidity"] / "marginal_associations.csv"
        std_path = runs["comorbidity"] / "standardized.csv"
        d = pd.read_csv(path)
        probabilities = pd.read_csv(std_path)
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7))
        ax = axes[0]
        ax.errorbar(
            d.odds_ratio, np.arange(len(d)), xerr=[d.odds_ratio - d.lower, d.upper - d.odds_ratio], fmt="o"
        )
        ax.set_yticks(
            np.arange(len(d)), d.outcome.replace({"HeartDiseaseorAttack": "MI or CHD"}) + " " + d.estimate
        )
        ax.axvline(1, lw=0.7, ls=":", color="gray")
        ax.set_xlabel("Odds ratio (95% interval)")
        for _, row in probabilities.iterrows():
            labels = ["p10", "p01", "p11", "heart", "stroke"]
            axes[1].bar(
                np.arange(5) + (row.status - 0.5) * 0.36,
                row[labels],
                width=0.36,
                label=f"Status {int(row.status)}",
            )
        axes[1].set_xticks(np.arange(5), ["10", "01", "11", "Heart", "Stroke"])
        axes[1].set_ylabel("Standardized probability")
        axes[1].legend(frameon=False, fontsize=7)
        source = pd.concat(
            [d.assign(panel="associations"), probabilities.assign(panel="standardized")], ignore_index=True
        )
        emit(
            18,
            source,
            fig,
            "Historical comorbidity associations and standardized probabilities. Joint cell labels give heart and stroke indicators in that order. The common reference is the full retained historical cohort.",
            empirical,
            "E11",
            [path, std_path],
        )
    write(out / "figure_sources.json", sources)
