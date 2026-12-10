"""Interactive review of the trajectory-reuse pilot results.

Run from the repository root:
    .venv/bin/streamlit run app/review_app.py

The app only reads files in results/. It shows saved values; it does not run the model and does not
recompute Vendi/DRR. The one live calculation is the artifact-threshold slider, which re-counts
flags from the saved per-image artifact scores (always labeled as recomputed).
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "results" / "metrics"
EXPS = ["branching", "equal_compute", "calibration", "smoke"]
SAVED_THRESHOLD = 1.4
F = 40
OP_LABEL = {"gaussian": "Additive Gaussian", "noise_aware": "Noise-aware Gaussian",
            "noise_resample": "Noise-resample"}
MAG = {"gaussian": "α", "noise_aware": "α", "noise_resample": "β"}

st.set_page_config(page_title="Trajectory reuse pilot review", layout="wide")


# ------------------------------------------------------------------ data

@st.cache_data
def load_images() -> pd.DataFrame:
    frames = []
    for e in EXPS:
        d = pd.read_csv(MET / f"{e}_metrics.csv")
        if "shared_from" not in d:
            d["shared_from"] = pd.NA
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["branch_step"] = df["branch_step"].astype("Int64")
    df["num_steps"] = df["num_steps"].astype("Int64")
    df["model_evals"] = df["model_evals"].astype("Int64")
    df["branch_index"] = df["key"].where(df.kind == "branch").str.rsplit("|", n=1).str[-1].astype("Int64")
    df["path"] = df["image"].map(lambda p: str(ROOT / p))
    df["shared_from"] = df["shared_from"].fillna("")
    return df


@st.cache_data
def load_summaries() -> dict:
    out = {e: pd.read_csv(MET / f"{e}_summary.csv") for e in ["branching", "calibration", "smoke"]}
    for d in out.values():
        d["branch_step"] = d["branch_step"].astype(int)
    out["equal_compute"] = pd.read_csv(MET / "equal_compute_equal_compute.csv")
    out["paired"] = json.loads((MET / "equal_compute_paired_vs_reduced.json").read_text())
    out["reference"] = {e: json.loads((MET / f"{e}_reference.json").read_text())
                        for e in ["branching", "calibration", "equal_compute"]}
    return out


df = load_images()
S = load_summaries()
PROMPTS = list(dict.fromkeys(df[df.exp == "branching"].prompt_id))
PROMPT_TEXT = dict(zip(df.prompt_id, df.prompt))


# ------------------------------------------------------------------ helpers

def fmt(x, nd=3):
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


def caption(r: pd.Series, threshold: float) -> str:
    parts = []
    if r.kind == "branch":
        parts.append(f"b{r.branch_index}")
    elif r.kind in ("root", "ref", "reduced"):
        parts.append(f"{r.kind} {r.root_id}" + (f" · {int(r.num_steps)} steps" if r.kind == "reduced" else ""))
    parts.append(f"CLIP {r.clip_score:.1f}")
    parts.append(f"art {r.artifact_score:.2f}" + (" FLAGGED" if r.artifact_score > threshold else ""))
    return " · ".join(parts)


def show_grid(rows: pd.DataFrame, threshold: float, ncols: int = 5, label_fn=None):
    rows = rows.reset_index(drop=True)
    for start in range(0, len(rows), ncols):
        cols = st.columns(ncols)
        for c, (_, r) in zip(cols, rows.iloc[start:start + ncols].iterrows()):
            with c:
                st.image(r.path, caption=label_fn(r) if label_fn else caption(r, threshold), width="stretch")


def root_row(exp: str, pid: str, rid: str) -> pd.Series | None:
    m = df[(df.exp == exp) & (df.kind == "root") & (df.prompt_id == pid) & (df.root_id == rid)]
    return None if m.empty else m.iloc[0]


def branches(exp, pid=None, rid=None, op=None, mag=None, step=None) -> pd.DataFrame:
    b = df[(df.exp == exp) & (df.kind == "branch")]
    if pid is not None:
        b = b[b.prompt_id == pid]
    if rid is not None:
        b = b[b.root_id == rid]
    if op is not None:
        b = b[b.operator == op]
    if mag is not None:
        b = b[b.alpha == mag]
    if step is not None:
        b = b[b.branch_step == step]
    return b.sort_values(["branch_step", "branch_index"])


def config_summary(exp: str, op: str, mag: float, step: int) -> pd.Series | None:
    if exp == "equal_compute":
        e = S["equal_compute"]
        m = e[(e.arm == f"reuse:{op}") & (e.evals_per_image == F - step)]
        return None if m.empty else m.iloc[0].rename({"lo": "drr_dino_lo", "hi": "drr_dino_hi"})
    s = S[exp]
    m = s[(s.operator == op) & (s.branch_step == step)]
    if "alpha" in s:
        m = m[m.alpha == mag]
    return None if m.empty else m.iloc[0]


def summary_metrics(s: pd.Series | None):
    if s is None:
        st.info("No saved configuration summary for this selection.")
        return
    c = st.columns(6)
    c[0].metric("DRR (DINOv2)", fmt(s.get("drr_dino")),
                help=f"95% CI [{fmt(s.get('drr_dino_lo'))}, {fmt(s.get('drr_dino_hi'))}] · saved value")
    c[1].metric("DRR (CLIP)", fmt(s.get("drr_clip")) if "drr_clip" in s else "–")
    c[2].metric("Distance to root", fmt(s.get("dist_to_original")) if "dist_to_original" in s else "–")
    c[3].metric("Near-duplicate rate", fmt(s.get("near_dup_freq"), 2) if "near_dup_freq" in s else "–")
    c[4].metric("CLIPScore", fmt(s.get("clip_score"), 2))
    c[5].metric("Artifact rate (saved, >1.4)", fmt(s.get("artifact_rate"), 2))
    st.caption(f"95% CI for DINOv2 DRR: [{s.get('drr_dino_lo'):.4f}, {s.get('drr_dino_hi'):.4f}] · "
               "configuration-level values pooled over all prompts and roots of this experiment.")


def ci_chart(data: pd.DataFrame, x: str, y: str, lo: str, hi: str, color: str, x_title: str, y_title: str,
             ref_line: float | None = 1.0):
    base = alt.Chart(data).encode(x=alt.X(f"{x}:Q", title=x_title), color=alt.Color(f"{color}:N", title=None))
    tips = [alt.Tooltip(c, format=".6f") if data[c].dtype.kind == "f" else c
            for c in [color, x, y, lo, hi] if c in data]
    line = base.mark_line(point=True).encode(y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=False)),
                                             tooltip=tips)
    bars = base.mark_rule().encode(y=f"{lo}:Q", y2=f"{hi}:Q")
    layers = [bars, line]
    if ref_line is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [ref_line]})).mark_rule(strokeDash=[4, 4], color="gray")
                      .encode(y="y:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.header("Trajectory reuse pilot")
    st.caption("SD 3.5 Medium · 512 px · Euler 40 steps · CFG 4.5 · 5 development prompts")
    threshold = st.slider("Artifact threshold (artifact_score >)", 1.0, 3.0, SAVED_THRESHOLD, 0.05,
                          help="Saved results use 1.4. Changing this only changes the FLAGGED labels and the "
                               "re-counted artifact rates in the 'Artifacts' tab; every saved metric is unchanged.")
    if threshold != SAVED_THRESHOLD:
        st.warning(f"Threshold {threshold:.2f} differs from the saved 1.4. Flags shown are recomputed in the app.")
    st.divider()
    st.caption("All diversity values (Vendi, DRR, CIs) are the saved pilot outputs. Nothing is recomputed.")

tabs = st.tabs(["Overview", "Branch explorer", "Parameter sweep", "Equal compute", "Image browser",
                "Artifacts & metric validity", "Notes"])

# ------------------------------------------------------------------ 1. overview

with tabs[0]:
    st.subheader("Aggregate results (saved values)")
    b = S["branching"].copy()
    b["operator_label"] = b.operator.map(OP_LABEL)
    nr10 = b[(b.operator == "noise_resample") & (b.branch_step == 4)].iloc[0]
    e = S["equal_compute"]
    p36 = S["paired"]["noise_resample@36"]
    c = st.columns(4)
    c[0].metric("Noise-resample DRR at 10%", fmt(nr10.drr_dino), help="Branching experiment, step 4 of 40")
    c[1].metric("Noise-resample DRR at 70%",
                fmt(b[(b.operator == "noise_resample") & (b.branch_step == 28)].drr_dino.iloc[0]))
    c[2].metric("Paired Δ DRR at 36 evals", f"{p36['mean_diff_drr']:+.3f}",
                help=f"95% CI [{p36['ci'][0]:+.4f}, {p36['ci'][1]:+.4f}] · reuse − independent")
    c[3].metric("Independent 36-step DRR",
                fmt(e[(e.arm == "independent_reduced") & (e.evals_per_image == 36)].drr_dino.iloc[0]))

    left, right = st.columns(2)
    with left:
        st.markdown("**Root-conditional DRR vs branch point** (branching, 95% CI)")
        ci_chart(b, "branch_frac", "drr_dino", "drr_dino_lo", "drr_dino_hi", "operator_label",
                 "Fraction of 40 steps completed before branching", "DINOv2 DRR")
    with right:
        st.markdown("**DRR at matched denoiser budgets** (equal compute, 95% CI)")
        ci_chart(e.rename(columns={"lo": "drr_dino_lo", "hi": "drr_dino_hi"}), "evals_per_image", "drr_dino",
                 "drr_dino_lo", "drr_dino_hi", "arm", "Denoiser evaluations per image", "DINOv2 DRR")

    left, right = st.columns(2)
    with left:
        st.markdown("**Within-root vs global Vendi** (raw, DINOv2)")
        rv = b.melt(id_vars=["operator_label", "branch_frac"],
                    value_vars=["vendi_dino_root_mean", "vendi_dino_global_mean"], var_name="group", value_name="vendi")
        rv["group"] = rv.group.map({"vendi_dino_root_mean": "within root (5 images)",
                                    "vendi_dino_global_mean": "global per prompt (15 images)"})
        st.altair_chart(alt.Chart(rv).mark_line(point=True).encode(
            x=alt.X("branch_frac:Q", title="Branch fraction"), y=alt.Y("vendi:Q", title="Vendi"),
            color=alt.Color("operator_label:N", title=None), strokeDash=alt.StrokeDash("group:N", title=None),
            tooltip=["operator_label", "group", "branch_frac", alt.Tooltip("vendi", format=".6f")]
        ).properties(height=300), width="stretch")
    with right:
        st.markdown("**CLIPScore and saved artifact rate vs branch point**")
        qa = b.melt(id_vars=["operator_label", "branch_frac"], value_vars=["clip_score", "artifact_rate"],
                    var_name="metric", value_name="value")
        st.altair_chart(alt.Chart(qa).mark_line(point=True).encode(
            x=alt.X("branch_frac:Q", title="Branch fraction"), y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color("operator_label:N", title=None),
            tooltip=["operator_label", "metric", "branch_frac", alt.Tooltip("value", format=".6f")]
        ).properties(height=130).facet(row=alt.Row("metric:N", title=None)).resolve_scale(y="independent"),
            width="stretch")
        ref = S["reference"]["branching"]
        st.caption(f"Independent full-schedule pool (65 images): CLIPScore {ref['clip_score']:.2f} ± "
                   f"{ref['clip_score_std']:.2f}, artifact rate {ref['artifact_rate']:.3f}.")

    st.markdown("**Paired differences at equal compute** (DRR reuse − independent, saved)")
    st.dataframe(pd.DataFrame([{"comparison": k, "mean Δ DRR": v["mean_diff_drr"], "CI lower": v["ci"][0],
                                "CI upper": v["ci"][1], "CI includes 0": v["ci"][0] <= 0 <= v["ci"][1]}
                               for k, v in S["paired"].items()]), hide_index=True, width="stretch")
    with st.expander("Full-precision summary tables"):
        which = st.radio("Table", ["branching", "equal_compute", "calibration", "smoke"], horizontal=True)
        st.dataframe(S[which], hide_index=True, width="stretch")

# ------------------------------------------------------------------ 2. branch explorer

with tabs[1]:
    st.subheader("Branch explorer: one root, one configuration")
    c = st.columns([1.2, 1.4, 0.8, 1.2, 1, 2])
    exp = c[0].selectbox("Experiment", ["branching", "equal_compute", "calibration", "smoke"], key="bx_exp")
    pids = list(dict.fromkeys(df[(df.exp == exp) & (df.kind == "branch")].prompt_id))
    pid = c[1].selectbox("Prompt", pids, key="bx_pid")
    rids = sorted(branches(exp, pid).root_id.unique())
    rid = c[2].selectbox("Root", rids, key="bx_rid")
    ops = sorted(branches(exp, pid, rid).operator.unique())
    op = c[3].selectbox("Operator", ops, format_func=lambda o: OP_LABEL[o], key="bx_op")
    mags = sorted(branches(exp, pid, rid, op).alpha.unique())
    mag = c[4].selectbox(MAG[op], mags, key="bx_mag")
    steps = sorted(branches(exp, pid, rid, op, mag).branch_step.unique())
    step = c[5].select_slider("Branch step (of 40)", steps, value=steps[0], key="bx_step",
                              format_func=lambda k: f"{k} ({k / F:.0%})")
    st.caption(f"Prompt: “{PROMPT_TEXT[pid]}”")

    sel = branches(exp, pid, rid, op, mag, step)
    sig = sel.branch_sigma.iloc[0]
    st.markdown(f"**σ at branch = {sig:.4f}** · remaining evaluations = {F - step} · "
                f"mean rms(Δz)/rms(z) = {sel.rms_ratio.mean():.3f} (this root)")
    summary_metrics(config_summary(exp, op, mag, step))
    if exp == "calibration":
        st.warning("Calibration root PNGs were overwritten by a same-seed rerun; the root image shown is the "
                   "second-run file, while its saved embeddings/CLIPScore come from the first run.")
    if (sel.shared_from == "branching").any():
        st.info("These branch images are shared with the branching experiment (same seeds).")

    r = root_row(exp, pid, rid)
    cols = st.columns([1, 5])
    with cols[0]:
        st.markdown("**Root (40 steps)**")
        if r is not None:
            st.image(r.path, caption=caption(r, threshold), width="stretch")
    with cols[1]:
        st.markdown(f"**{len(sel)} branches**")
        show_grid(sel, threshold, ncols=5)

    compare = st.toggle("Compare with a second configuration of the same root", key="bx_cmp")
    if compare:
        c2 = st.columns(3)
        op2 = c2[0].selectbox("Operator", ops, index=(ops.index(op) + 1) % len(ops),
                              format_func=lambda o: OP_LABEL[o], key="bx_op2")
        mags2 = sorted(branches(exp, pid, rid, op2).alpha.unique())
        mag2 = c2[1].selectbox(MAG[op2], mags2, key="bx_mag2")
        steps2 = sorted(branches(exp, pid, rid, op2, mag2).branch_step.unique())
        step2 = c2[2].select_slider("Branch step", steps2, value=step if step in steps2 else steps2[0],
                                    key="bx_step2", format_func=lambda k: f"{k} ({k / F:.0%})")
        sel2 = branches(exp, pid, rid, op2, mag2, step2)
        summary_metrics(config_summary(exp, op2, mag2, step2))
        show_grid(sel2, threshold, ncols=5)
        if step2 == step:
            st.caption("Same branch step: branch bᵢ in both rows used the same noise seed, so columns are paired.")
        else:
            st.caption("Different branch steps: branch seeds depend on the step, so columns are not paired.")

    with st.expander("Per-image values for these branches"):
        st.dataframe(sel[["key", "branch_seed", "branch_sigma", "rms_ratio", "clip_score", "artifact_score",
                          "artifact", "model_evals", "denoise_s", "decode_s", "total_s", "image"]],
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3. parameter sweep

with tabs[2]:
    st.subheader("Parameter sweep: hold everything else fixed, vary one parameter")
    c = st.columns([1.2, 1.4, 0.8, 1, 1.6])
    exp = c[0].selectbox("Experiment", ["branching", "calibration", "smoke", "equal_compute"], key="sw_exp")
    pids = list(dict.fromkeys(df[(df.exp == exp) & (df.kind == "branch")].prompt_id))
    pid = c[1].selectbox("Prompt", pids, key="sw_pid")
    rid = c[2].selectbox("Root", sorted(branches(exp, pid).root_id.unique()), key="sw_rid")
    bidx = c[3].selectbox("Branch index", sorted(branches(exp, pid, rid).branch_index.unique()), key="sw_b")
    vary = c[4].radio("Vary", ["Branch step", "Magnitude (α/β)"], horizontal=True, key="sw_vary")
    allb = branches(exp, pid, rid)
    allb = allb[allb.branch_index == bidx]

    r = root_row(exp, pid, rid)
    left, right = st.columns([1, 6])
    with left:
        st.markdown("**Root**")
        if r is not None:
            st.image(r.path, caption=caption(r, threshold), width="stretch")
    with right:
        if vary == "Branch step":
            mag_by_op = {}
            for o in sorted(allb.operator.unique()):
                ms = sorted(allb[allb.operator == o].alpha.unique())
                mag_by_op[o] = ms[-1] if len(ms) == 1 else st.selectbox(f"{OP_LABEL[o]} {MAG[o]}", ms,
                                                                         key=f"sw_m_{o}", index=len(ms) - 1)
            steps = sorted(allb.branch_step.unique())
            hdr = st.columns(len(steps))
            for h, k in zip(hdr, steps):
                h.markdown(f"**step {k} ({k / F:.0%})**  \nσ = {df[df.branch_step == k].branch_sigma.iloc[0]:.3f}")
            for o, m in mag_by_op.items():
                st.markdown(f"*{OP_LABEL[o]}, {MAG[o]} = {m:g}*")
                row = st.columns(len(steps))
                for cc, k in zip(row, steps):
                    x = allb[(allb.operator == o) & (allb.alpha == m) & (allb.branch_step == k)]
                    with cc:
                        if x.empty:
                            st.caption("not run")
                        else:
                            st.image(x.iloc[0].path, caption=caption(x.iloc[0], threshold), width="stretch")
            st.caption("Branch seeds include the branch step, so the noise differs across columns; "
                       "within a column, all operators received the same noise.")
        else:
            steps = sorted(allb.branch_step.unique())
            k = st.select_slider("Branch step", steps, key="sw_k", format_func=lambda k: f"{k} ({k / F:.0%})")
            sub = allb[allb.branch_step == k]
            for o in sorted(sub.operator.unique()):
                so = sub[sub.operator == o].sort_values("alpha")
                st.markdown(f"*{OP_LABEL[o]}*")
                row = st.columns(max(len(so), 3))
                for cc, (_, x) in zip(row, so.iterrows()):
                    with cc:
                        st.image(x.path, caption=f"{MAG[o]} = {x.alpha:g} · " + caption(x, threshold),
                                 width="stretch")
            if exp != "calibration":
                st.info("Only the calibration experiment swept magnitudes; other experiments used one value per operator.")

# ------------------------------------------------------------------ 4. equal compute

with tabs[3]:
    st.subheader("Equal compute: fresh noise with fewer steps vs reuse at the same budget")
    c = st.columns([1.5, 2.5])
    pid = c[0].selectbox("Prompt", PROMPTS, key="ec_pid")
    budget = c[1].select_slider("Denoiser evaluations per image", [10, 20, 30, 36], value=30, key="ec_b")
    e = S["equal_compute"]
    rows = e[e.evals_per_image == budget]
    cols = st.columns(len(rows))
    for cc, (_, r) in zip(cols, rows.iterrows()):
        key = f"{r.arm.split(':')[-1]}@{budget}"
        pdiff = S["paired"].get(key) if r.arm != "independent_reduced" else None
        cc.metric(r.arm, fmt(r.drr_dino),
                  delta=None if pdiff is None else f"{pdiff['mean_diff_drr']:+.3f} vs independent",
                  help=f"95% CI [{r.lo:.4f}, {r.hi:.4f}]" + (
                      "" if pdiff is None else f" · paired Δ CI [{pdiff['ci'][0]:+.4f}, {pdiff['ci'][1]:+.4f}]"))
        cc.caption(f"CLIP {r.clip_score:.2f} · artifacts {r.artifact_rate:.3f} · {r.sec_per_image:.1f} s/img")
    if budget == 36:
        st.warning("At 36 evaluations the latency gap is thermal throttling (independent images ran last); "
                   "the paired CI includes 0, which does not establish equivalence.")
    ec = df[(df.exp == "equal_compute") & (df.prompt_id == pid)]

    st.markdown(f"**Independent, {budget} steps from fresh noise** (3 groups of 5, as grouped in the analysis)")
    red = ec[(ec.kind == "reduced") & (ec.num_steps == budget)].sort_values("root_id")
    for g in range(3):
        grp = red.iloc[g * 5:(g + 1) * 5]
        st.caption(f"group {g}: {', '.join(grp.root_id)}")
        show_grid(grp, threshold, ncols=5)
    for op in ["noise_resample", "gaussian"]:
        br = ec[(ec.kind == "branch") & (ec.operator == op) & (ec.branch_step == F - budget)]
        if br.empty:
            st.caption(f"{OP_LABEL[op]}: not run at {budget} evaluations.")
            continue
        st.markdown(f"**Reuse, {OP_LABEL[op]}: branch at step {F - budget}, {budget} remaining evaluations**")
        for rid in sorted(br.root_id.unique()):
            rr = br[br.root_id == rid].sort_values("branch_index")
            root = root_row("equal_compute", pid, rid)
            cols = st.columns([1, 5])
            with cols[0]:
                if root is not None:
                    st.image(root.path, caption=f"root {rid} (40 steps)", width="stretch")
            with cols[1]:
                show_grid(rr, threshold, ncols=5)

# ------------------------------------------------------------------ 5. image browser

with tabs[4]:
    st.subheader("Image browser: filter, sort, select rows to view")
    c = st.columns(6)
    f_exp = c[0].multiselect("Experiment", EXPS, default=["branching"])
    f_kind = c[1].multiselect("Kind", ["root", "ref", "reduced", "branch"], default=["branch"])
    f_pid = c[2].multiselect("Prompt", PROMPTS)
    f_op = c[3].multiselect("Operator", sorted(df.operator.dropna().unique()))
    f_step = c[4].multiselect("Branch step", sorted(df.branch_step.dropna().unique()))
    f_flag = c[5].selectbox("Flag (current threshold)", ["all", "flagged only", "unflagged only"])
    v = df[df.exp.isin(f_exp) & df.kind.isin(f_kind)]
    if f_pid:
        v = v[v.prompt_id.isin(f_pid)]
    if f_op:
        v = v[v.operator.isin(f_op)]
    if f_step:
        v = v[v.branch_step.isin(f_step)]
    if f_flag != "all":
        v = v[(v.artifact_score > threshold) == (f_flag == "flagged only")]
    sort_col = st.selectbox("Sort by", ["artifact_score", "clip_score", "rms_ratio", "total_s", "branch_sigma", "key"])
    v = v.sort_values(sort_col, ascending=st.toggle("Ascending", value=False) if sort_col != "key" else True)
    st.caption(f"{len(v)} images match. Select rows in the table (shift/cmd-click for several, up to 12 shown).")
    show_cols = ["exp", "kind", "prompt_id", "root_id", "operator", "alpha", "branch_step", "branch_sigma",
                 "branch_index", "num_steps", "clip_score", "artifact_score", "rms_ratio", "total_s", "key"]
    ev = st.dataframe(v[show_cols], hide_index=True, width="stretch", height=320,
                      on_select="rerun", selection_mode="multi-row", key="ib_table")
    picked = v.iloc[ev.selection.rows[:12]] if ev.selection.rows else v.head(0)
    if not picked.empty:
        show_grid(picked, threshold, ncols=4,
                  label_fn=lambda r: f"{r.exp} · {r.kind} · {r.prompt_id} {r.root_id}"
                                     + (f" · {r.operator} {r.alpha:g} step {r.branch_step} b{r.branch_index}"
                                        if r.kind == "branch" else "") + " · " + caption(r, threshold))
        with st.expander("All saved fields for the selected images"):
            st.dataframe(picked.drop(columns=["path"]), hide_index=True, width="stretch")
    if len(v):
        st.markdown("**Distributions of the filtered images**")
        l, r_ = st.columns(2)
        with l:
            st.altair_chart(alt.layer(
                alt.Chart(v).mark_bar(opacity=0.8).encode(
                    x=alt.X("artifact_score:Q", bin=alt.Bin(maxbins=40), title="artifact_score"),
                    y="count()", color=alt.Color("operator:N", title=None)),
                alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color="red").encode(x="t:Q")
            ).properties(height=260), width="stretch")
        with r_:
            st.altair_chart(alt.Chart(v).mark_circle(size=35, opacity=0.6).encode(
                x=alt.X("artifact_score:Q", scale=alt.Scale(zero=False)),
                y=alt.Y("clip_score:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("operator:N", title=None),
                tooltip=["key", alt.Tooltip("artifact_score", format=".4f"), alt.Tooltip("clip_score", format=".3f")]
            ).properties(height=260), width="stretch")

# ------------------------------------------------------------------ 6. artifacts & metric validity

with tabs[5]:
    st.subheader("Artifacts and metric validity")
    st.markdown("**Calibration (open_soccer): saved diversity vs saved artifact rate.** Points in the upper right "
                "scored as diverse while every image was corrupted.")
    cal = S["calibration"].copy()
    cal["config"] = cal.operator.map(OP_LABEL) + " " + cal.operator.map(MAG) + "=" + cal.alpha.map("{:g}".format)
    st.altair_chart(alt.Chart(cal).mark_point(size=90, filled=True).encode(
        x=alt.X("artifact_rate:Q", title="Saved artifact rate (>1.4)"),
        y=alt.Y("drr_dino:Q", title="DINOv2 DRR", scale=alt.Scale(zero=False)),
        color=alt.Color("operator:N", title=None), shape=alt.Shape("branch_step:N", title="step"),
        tooltip=["config", "branch_step", alt.Tooltip("drr_dino", format=".4f"),
                 alt.Tooltip("artifact_rate", format=".3f"), alt.Tooltip("clip_score", format=".3f")]
    ).properties(height=300), width="stretch")

    st.markdown(f"**Artifact rate per configuration at threshold {threshold:.2f}** "
                "(recomputed here by counting saved scores) vs the saved rate at 1.4")
    exp = st.radio("Experiment", ["branching", "equal_compute", "calibration", "smoke"], horizontal=True, key="ar_exp")
    sub = df[df.exp == exp].copy()
    sub["config"] = sub.kind.where(sub.kind != "branch", sub.operator + " " + sub.alpha.map("{:g}".format)
                                   + " @step " + sub.branch_step.astype(str))
    sub.loc[sub.kind == "reduced", "config"] = "reduced " + sub.num_steps.astype(str) + " steps"
    tbl = sub.groupby("config").agg(images=("key", "size"), saved_flagged=("artifact", "sum"),
                                    recount=("artifact_score", lambda s: int((s > threshold).sum())),
                                    max_score=("artifact_score", "max")).reset_index()
    tbl["saved_rate"] = tbl.saved_flagged / tbl.images
    tbl["rate_at_threshold"] = tbl.recount / tbl.images
    st.dataframe(tbl, hide_index=True, width="stretch")

    band = st.slider("Show images with artifact_score within ± of the threshold", 0.02, 0.5, 0.1, 0.02)
    near = sub[(sub.artifact_score - threshold).abs() <= band].sort_values("artifact_score", ascending=False)
    st.caption(f"{len(near)} images near the threshold (useful for judging where it should sit). Showing up to 20.")
    show_grid(near.head(20), threshold, ncols=5,
              label_fn=lambda r: f"{r.config} · {r.prompt_id} · art {r.artifact_score:.3f}")

# ------------------------------------------------------------------ 7. notes

with tabs[6]:
    st.subheader("What this app shows, and caveats")
    st.markdown("""
* **Saved values only.** Vendi, DRR, CIs and paired differences come from `results/metrics/`. Nothing is
  recomputed. The artifact-threshold slider only re-counts flags from saved per-image `artifact_score` values.
* **DRR** is root-conditional: the Vendi of one root's branches divided by the mean Vendi of equal-sized random
  subsets of that prompt's independent full-schedule images, averaged over roots and prompts. It is a ratio of
  embedding-based scores, not a measure of creativity. Per-root and per-prompt DRR values were never saved.
* **Step fraction ≠ noise fraction.** With shift 3.0, step 4 of 40 (10%) is at σ = 0.963.
* **Seeds.** Within one branch step, all operators share branch seeds (paired). Across steps, seeds differ.
* **Equal compute.** The 36-evaluation reuse images are shared with the branching experiment. Latency at 36 is
  confounded by thermal throttling. Use denoiser evaluations as the cost measure.
* **Artifact score** = latent-scale (8×8 block) high-frequency energy relative to the prompt's independent images.
  The threshold of 1.4 was chosen on one prompt and has a thin margin. The `quality` column is a rejected
  sharpness proxy and is not shown.
* **Calibration roots** were overwritten by a same-seed rerun after their embeddings were computed.
* **Scope.** One model, one resolution, five development prompts, three roots per prompt, no human ratings.
  Semantic commitment is an interpretation, not a measurement.
""")
