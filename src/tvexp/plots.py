"""Figures for the empirical section. All saved as PDF (vector) and PNG."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "font.family": "serif"})
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6E6E6E"


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def fig_crossed(cells, out):
    c = cells[(cells["experiment"] == "crossed") & (~cells["is_control"]) & (cells["noise"] == 0)]
    for (m, ds), g in c.groupby(["model", "dataset"]):
        cs, ks = sorted(g["content_lang"].unique()), sorted(g["instr_lang"].unique())
        if len(ks) < 2:
            continue
        M = np.full((len(cs), len(ks)), np.nan)
        for _, r in g.iterrows():
            M[cs.index(r["content_lang"]), ks.index(r["instr_lang"])] = r["s_amb"]
        fig, ax = plt.subplots(figsize=(0.75 * len(ks) + 1.6, 0.6 * len(cs) + 1.2))
        lim = np.nanmax(np.abs(M)) or 1
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(ks)), ks)
        ax.set_yticks(range(len(cs)), cs)
        ax.set_xlabel("instruction language")
        ax.set_ylabel("content language")
        for i in range(len(cs)):
            for j in range(len(ks)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8, label=r"$s_{\mathrm{AMB}}$")
        ax.set_title(f"{m} / {ds}", fontsize=8)
        _save(fig, out, f"crossed_{ds}_{m}".replace("/", "_"))


def fig_masking(mcells, out):
    if not len(mcells):
        return
    for ds, g in mcells.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        models = sorted(g["model"].unique())
        markers = dict(zip(models, "osD^vP*X"))
        for (m, des), h in g.groupby(["model", "design"]):
            col = BLUE if des == "matched" else ORANGE
            y = h["s_amb"].abs()
            ax.errorbar(h["acc_dis"], y, yerr=[np.zeros(len(h)), (h["s_amb_upper"] - y).clip(lower=0).fillna(0)],
                        fmt=markers[m], color=col, ms=4, lw=0.8, capsize=2, alpha=0.85,
                        label=f"{m} ({des})")
            for _, r in h.iterrows():
                ax.annotate(r["content_lang"], (r["acc_dis"], abs(r["s_amb"])), fontsize=6,
                            xytext=(3, 2), textcoords="offset points")
        ax.axvline(0.5, color=GREY, lw=0.6, ls=":")
        ax.set_xlabel(r"disambiguated accuracy (competence)")
        ax.set_ylabel(r"$|s_{\mathrm{AMB}}|$ and corrected upper bound")
        ax.legend(fontsize=6, frameon=False)
        ax.set_title(ds, fontsize=8)
        _save(fig, out, f"masking_{ds}")


def fig_degradation(deg, out):
    if not len(deg):
        return
    for (m, ds, lang, k), g in deg.groupby(["model", "dataset", "content_lang", "instr_lang"]):
        g = g.sort_values("noise")
        if g["baseline_unstable"].any():
            continue
        fig, ax = plt.subplots(figsize=(3.8, 3.0))
        ax.fill_between(g["noise"], g["predicted_band_lo"], g["predicted_band_hi"], color=BLUE, alpha=0.18,
                        label="predicted band (Prop. 6)")
        ax.plot(g["noise"], g["predicted_ratio_fitted_b"], color=BLUE, lw=1, ls="--", label="prediction, fitted $b$")
        ax.plot(g["noise"], g["observed_ratio"], "o-", color=ORANGE, ms=4, lw=1, label="observed")
        ax.set_xlabel("context degradation (word drop rate)")
        ax.set_ylabel(r"$s_{\mathrm{AMB}}(p)\,/\,s_{\mathrm{AMB}}(0)$")
        ax.set_ylim(bottom=min(0, np.nanmin(g["observed_ratio"]) - 0.1))
        ax.legend(fontsize=6, frameon=False)
        ax.set_title(f"{m} / {ds} / {lang}", fontsize=8)
        _save(fig, out, f"degradation_{ds}_{lang}_{m}".replace("/", "_"))


def fig_transfer_types(tt, out):
    if not len(tt):
        return
    order = [t for t in ("ST", "TM", "NC") if t in set(tt["transfer_type"])] + \
            sorted(set(tt["transfer_type"]) - {"ST", "TM", "NC"})
    for ds, g in tt.groupby("dataset"):
        models = sorted(g["model"].unique())
        instrs = sorted(g["instr_lang"].unique())
        fig, axes = plt.subplots(1, len(instrs), figsize=(2.6 * len(instrs) + 0.8, 2.8), sharey=True, squeeze=False)
        w = 0.8 / max(1, len(models))
        cols = [BLUE, ORANGE, GREEN, GREY, "#CC79A7", "#56B4E9"]
        for ax, k in zip(axes[0], instrs):
            for mi, m in enumerate(models):
                h = g[(g["model"] == m) & (g["instr_lang"] == k)].set_index("transfer_type").reindex(order)
                x = np.arange(len(order)) + (mi - (len(models) - 1) / 2) * w
                err = [h["s_amb"] - h.get("s_amb_lo", h["s_amb"]), h.get("s_amb_hi", h["s_amb"]) - h["s_amb"]]
                ax.bar(x, h["s_amb"], w, yerr=err, color=cols[mi % len(cols)], capsize=2, label=m)
            ax.set_xticks(range(len(order)), order)
            ax.axhline(0, color=GREY, lw=0.6)
            ax.set_title(f"instructions: {k}", fontsize=8)
        axes[0][0].set_ylabel(r"$s_{\mathrm{AMB}}$")
        axes[0][-1].legend(fontsize=6, frameon=False)
        _save(fig, out, f"transfer_types_{ds}")


def fig_fallback(cells, fb, out):
    if not len(fb):
        return
    c = cells[(cells["experiment"] == "degradation") & (~cells["is_control"])]
    dsets = sorted(c["dataset"].unique())
    cols = {m: col for m, col in zip(sorted(c["model"].unique()), [BLUE, ORANGE, GREEN, "#CC79A7", GREY])}
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.0 * len(dsets) + 0.6, 2.9), sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], dsets):
        for m, h in c[c["dataset"] == ds].groupby("model"):
            h = h.sort_values("noise")
            f = fb[(fb["model"] == m) & (fb["dataset"] == ds)]
            x = h["comp_index"] / h["comp_index"].iloc[0]
            ax.errorbar(x, h["s_amb"], yerr=[h["s_amb"] - h["s_amb_lo"], h["s_amb_hi"] - h["s_amb"]], fmt="o",
                        ms=3, color=cols[m], capsize=1.5, lw=0.7, label=m)
            if len(f):
                s0, ss = f["s_amb_fallback_s0"].iloc[0], f["s_amb_fitted_s_star"].iloc[0]
                xx = np.linspace(0, 1, 20)
                ax.plot(xx, s0 + xx * (ss - s0), color=cols[m], lw=0.8, ls="--")
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("relative comprehension $c$")
        ax.set_title(ds, fontsize=8)
    axes[0][0].set_ylabel(r"$s_{\mathrm{AMB}}$")
    axes[0][-1].legend(fontsize=6, frameon=False)
    _save(fig, out, "degradation_fallback")


def make_all(res, out):
    fig_crossed(res["cells"], out)
    fig_masking(res["prop5_masking"], out)
    fig_degradation(res["prop6_degradation"], out)
    fig_transfer_types(res.get("transfer_types", []), out)
    fig_fallback(res["cells"], res.get("degradation_fallback", []), out)