import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_engineering.sources import digest

from .io import write

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#525252"]
CAPTIONS = {
    2: "Analytical sensitivity and specificity with simultaneous DKW envelopes centred on the population rates.",
    3: "All 441 deterministic threshold pairs. Filled blue points meet the population constraints. The star identifies the minimax optimum at the reference policy.",
    4: "Sufficient balanced stratum sample sizes as a function of feasibility margin and group count for two domains.",
    5: "Two-sided objective enclosure under prescribed radii. The upper curve ends when the conservative feasible set becomes empty.",
    6: "Analytical prevalence shift at the operating point given in the configuration. Sensitivity, specificity and their mean remain fixed.",
}


def save(out, num, fig, source, caption, classification, experiment):
    stem = f"figure{num:02}"
    fig.tight_layout()
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    write(
        out / (stem + ".json"),
        {
            "caption": caption,
            "classification": classification,
            "experiment": experiment,
            "source": source.name,
            "source_sha256": digest(source),
        },
    )
    (out / (stem + ".tex")).write_text(
        "\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{"
        + stem
        + ".pdf}\n\\caption{"
        + caption
        + "}\n\\end{figure}\n"
    )


def figures(out, source):
    import shutil

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.prop_cycle": plt.cycler(color=COLORS),
            "svg.fonttype": "none",
        }
    )
    for n in range(2, 7):
        path = out / f"figure{n:02}.csv"
        if path.resolve() != (source / path.name).resolve():
            shutil.copyfile(source / path.name, path)
        d = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(3.5, 2.65))
        if n == 2:
            for col, label, color in [("se", "Sensitivity", COLORS[0]), ("sp", "Specificity", COLORS[1])]:
                ax.plot(d.t, d[col], label=label, color=color)
                ax.fill_between(d.t, d[col + "_lower"], d[col + "_upper"], alpha=0.16, color=color)
            ax.set(xlabel="Score threshold", ylabel="Operating characteristic")
        elif n == 3:
            ax.scatter(d.t0, d.t1, s=5, color="#cbcbcb", label="Infeasible")
            f = d[d.feasible]
            ax.scatter(f.t0, f.t1, s=11, label="Feasible")
            ax.plot([0, 1], [0, 1], lw=0.7, ls="--", color="#666666", label="Shared threshold")
            o = d[d.optimum]
            ax.scatter(o.t0, o.t1, marker="*", s=90, color=COLORS[1], label="Optimum / reference")
            ax.set(xlabel="Group 1 threshold", ylabel="Group 2 threshold")
        elif n == 4:
            for G, f in d.groupby("groups"):
                ax.loglog(f.gamma, f.n, label=f"G = {G}")
            ax.set(xlabel="Feasibility margin", ylabel="Sufficient stratum size")
        elif n == 5:
            for k in ["lower", "population", "upper", "gap"]:
                ax.plot(d.radius, d[k], label=k.capitalize())
            ax.set(xlabel="Uncertainty radius", ylabel="Objective or gap")
        else:
            for k in ["precision", "f1", "sensitivity", "specificity", "balanced_accuracy"]:
                ax.plot(d.prevalence, d[k], label=k.replace("_", " ").capitalize())
            ax.set(xlabel="Recorded prevalence", ylabel="Metric")
        ax.legend(frameon=False, fontsize=6)
        save(
            out,
            n,
            fig,
            path,
            CAPTIONS[n],
            "Analytical mathematical result" if n != 3 else "Synthetic numerical result",
            "E05/E09",
        )
