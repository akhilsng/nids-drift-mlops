import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

ROOT = Path(__file__).resolve().parents[2]
PRED_FILE = ROOT / "logs" / "nids_predictions.csv"
DRIFT_FILE = ROOT / "logs" / "drift_detection.csv"
PIPE_FILE = ROOT / "logs" / "pipeline_log.json"
PROMO_FILE = ROOT / "models" / "promotion_log.json"
COMPARE_FILE = ROOT / "experiments" / "results" / "model_comparison.csv"
SIM_FILE = ROOT / "experiments" / "results" / "sim.json"

NEEDED_FLOWS = 1100  # 1000 reference + 100 current
GREEN, AMBER, RED, BLUE, GREY = "#2ecc71", "#f5a623", "#ff4b4b", "#4c9be8", "#8b93a1"
STATUS_COLORS = {
    "NO_DRIFT": GREEN, "MODERATE_DRIFT": AMBER, "SIGNIFICANT_DRIFT": RED,
    "PROMOTED": GREEN, "NOT_PROMOTED": AMBER, "COMPLETED": GREEN,
    "SUCCESS": GREEN, "FAILED": RED, "SKIPPED": GREY,
}

st.set_page_config(
    page_title="NIDS MLOps Dashboard",
    page_icon=":material/shield:",
    layout="wide",
)

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
div[data-testid="stMetric"] {
    background: #161b26; border: 1px solid #262d3d;
    border-radius: 12px; padding: 14px 18px;
}
div[data-testid="stMetricLabel"] p {color: #8b93a1;}
.pill {display: inline-block; padding: 5px 16px; border-radius: 999px;
       font-weight: 700; font-size: 0.85rem; color: #0e1117;}
.stage {background: #161b26; border: 1px solid #262d3d; border-radius: 12px;
        padding: 16px; text-align: center; height: 100%;}
.stage small {color: #8b93a1;}
.stage b {font-size: 1.1rem;}
</style>
""",
    unsafe_allow_html=True,
)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def read_csv(path):
    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        return None if df.empty else df
    except Exception:
        return None


def load_predictions():
    df = read_csv(PRED_FILE)
    if df is None:
        return None
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if "source" not in df.columns:
        df["source"] = "LIVE"
    df["flow"] = (
        df["src_ip"].astype(str) + ":" + df["src_port"].astype(str)
        + " -> " + df["dst_ip"].astype(str) + ":" + df["dst_port"].astype(str)
    )
    names = {6: "TCP", 17: "UDP", 1: "ICMP"}
    df["protocol_name"] = df["protocol"].map(names).fillna("Other")
    return df


def pill(text, color=None):
    color = color or STATUS_COLORS.get(str(text).upper().replace(" ", "_"), GREY)
    label = str(text).replace("_", " ").title()
    return f'<span class="pill" style="background:{color}">{label}</span>'


def stage(title, value, note=""):
    color = STATUS_COLORS.get(str(value).upper().replace(" ", "_"), GREY)
    return (
        f'<div class="stage"><small>{title}</small><br>'
        f'<b style="color:{color}">{str(value).replace("_", " ").title()}</b>'
        f"<br><small>{note}</small></div>"
    )


all_preds = load_predictions()
preds = all_preds
drift = read_csv(DRIFT_FILE)
pipe = read_json(PIPE_FILE)
promo = read_json(PROMO_FILE)

with st.sidebar:
    st.header("Controls")
    auto = st.toggle("Auto-refresh every 5 s", value=True)
    if preds is not None:
        sources = sorted(preds["source"].astype(str).unique())
        chosen = st.multiselect("Traffic source", sources, default=sources)
        preds = preds[preds["source"].astype(str).isin(chosen)]
    st.caption("Reads logs/ and models/ written by the NIDS pipeline.")

if auto:
    st_autorefresh(interval=5000, key="nids_refresh")

live_n = (
    0 if all_preds is None
    else int((all_preds["source"].astype(str).str.upper() == "LIVE").sum())
)
if drift is None or live_n < NEEDED_FLOWS:
    worst = "COLLECTING_DATA"
else:
    states = set(drift["drift_status"].astype(str))
    worst = (
        "SIGNIFICANT_DRIFT" if "SIGNIFICANT_DRIFT" in states
        else "MODERATE_DRIFT" if "MODERATE_DRIFT" in states
        else "NO_DRIFT"
    )

left, right = st.columns([4, 1])
left.title("NIDS MLOps Dashboard")
left.caption(
    "Real-time network intrusion detection with drift monitoring, "
    "retraining and a model promotion gate."
)
right.markdown(
    "<div style='text-align:right;padding-top:1.4rem'>"
    + pill(worst)
    + "</div>",
    unsafe_allow_html=True,
)

has_preds = preds is not None and not preds.empty

tab_over, tab_live, tab_drift, tab_pipe, tab_models = st.tabs(
    ["Overview", "Live traffic", "Drift monitoring", "MLOps pipeline", "Models & experiments"]
)


with tab_over:
    if not has_preds:
        st.info("No predictions yet. Start the capture with:  python -m src.live.nids")
    else:
        total = len(preds)
        attacks = int((preds["prediction"] == 1).sum())
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Flows scored", f"{total:,}")
        c2.metric("Attacks flagged", f"{attacks:,}  ({attacks / total:.1%})")
        c3.metric("Mean attack probability", f"{preds['attack_probability'].mean():.1%}")
        c4.metric("Highest probability", f"{preds['attack_probability'].max():.1%}")
        c5.metric("Drift status", {"SIGNIFICANT_DRIFT": "Alert", "MODERATE_DRIFT": "Warning", "NO_DRIFT": "Stable"}.get(worst, "Collecting"))

        st.subheader("Attack probability per flow")
        series = preds[["flow", "attack_probability", "packets"]].reset_index(drop=True)
        series["n"] = series.index + 1
        area = alt.Chart(series).mark_area(
            opacity=0.25, color=BLUE, line={"color": BLUE}
        ).encode(
            x=alt.X("n:Q", title="Flow number (chronological)"),
            y=alt.Y("attack_probability:Q", title="P(attack)", scale=alt.Scale(domain=[0, 1])),
            tooltip=["flow", "attack_probability", "packets"],
        )
        rule = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
            color=RED, strokeDash=[6, 4]
        ).encode(y="y:Q")
        st.altair_chart((area + rule).properties(height=300), width="stretch")
        st.caption("Dashed red line = 0.5 decision threshold used by the model.")

        st.subheader("Most recent flows")
        recent = preds.sort_values("timestamp", ascending=False).head(10)
        st.dataframe(
            recent[["timestamp", "flow", "protocol_name", "packets", "bytes", "label", "attack_probability", "source"]],
            hide_index=True,
            width="stretch",
            column_config={
                "attack_probability": st.column_config.ProgressColumn(
                    "P(attack)", min_value=0.0, max_value=1.0, format="percent"
                ),
            },
        )


with tab_live:
    if not has_preds:
        st.info("Waiting for live traffic.")
    else:
        flagged = preds[preds["prediction"] == 1]
        if flagged.empty:
            st.success("No attack flows flagged in the selected traffic.")
        else:
            st.error(f"{len(flagged)} flow(s) flagged as attacks")
            st.dataframe(
                flagged[["timestamp", "flow", "packets", "bytes", "attack_probability", "source"]],
                hide_index=True,
                width="stretch",
            )

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Probability distribution")
            hist = alt.Chart(preds[["attack_probability"]]).mark_bar(color=BLUE).encode(
                x=alt.X("attack_probability:Q", bin=alt.Bin(maxbins=20), title="P(attack)"),
                y=alt.Y("count():Q", title="Flows"),
            )
            st.altair_chart(hist.properties(height=280), width="stretch")
        with col_b:
            st.subheader("Protocol mix")
            mix = preds["protocol_name"].value_counts().rename_axis("protocol").reset_index(name="flows")
            donut = alt.Chart(mix).mark_arc(innerRadius=60).encode(
                theta="flows:Q",
                color=alt.Color("protocol:N", legend=alt.Legend(title=None),
                scale=alt.Scale(domain=["TCP", "UDP", "ICMP", "Other"],
                                range=[BLUE, AMBER, GREEN, GREY])),
                tooltip=["protocol", "flows"],
            )
            st.altair_chart(donut.properties(height=280), width="stretch")

        col_c, col_d = st.columns(2)
        with col_c:
            st.subheader("Top destination ports")
            ports = preds["dst_port"].astype(str).value_counts().head(10).rename_axis("port").reset_index(name="flows")
            bars = alt.Chart(ports).mark_bar(color=BLUE).encode(
                x=alt.X("flows:Q", title="Flows"),
                y=alt.Y("port:N", sort="-x", title="Destination port"),
            )
            st.altair_chart(bars.properties(height=280), width="stretch")
        with col_d:
            st.subheader("Top destinations")
            top = (
                preds.groupby("dst_ip")
                .agg(flows=("flow", "count"), packets=("packets", "sum"),
                     bytes=("bytes", "sum"), max_probability=("attack_probability", "max"))
                .sort_values("bytes", ascending=False)
                .head(10)
                .reset_index()
            )
            st.dataframe(
                top, hide_index=True, width="stretch",
                column_config={
                    "max_probability": st.column_config.ProgressColumn(
                        "Max P(attack)", min_value=0.0, max_value=1.0, format="percent"
                    ),
                },
            )


with tab_drift:
    live_n = 0 if all_preds is None else int((all_preds["source"].astype(str).str.upper() == "LIVE").sum())
    st.progress(
        min(live_n / NEEDED_FLOWS, 1.0),
        text=f"Live flows collected: {live_n:,} / {NEEDED_FLOWS:,} "
             "(1,000 reference + 100 current window)",
    )
    if drift is None:
        st.info(
            "Drift detection needs 1,100 live flows. Keep the capture running "
            "and press Ctrl+C to stop; then run:  python -m src.drift.detector"
        )
    else:
        if live_n < NEEDED_FLOWS:
            st.warning("The results below come from an earlier drift run on a different log. "
                       "Collect 1,100 live flows, then re-run the detector for a current result.")
        cols = st.columns(len(drift))
        for col, (_, row) in zip(cols, drift.iterrows()):
            col.metric(str(row["feature"]).replace("_", " ").title(), f"PSI {row['psi']:.3f}", f"KS p = {row['ks_p_value']:.3f}", delta_color="off")
            col.markdown(pill(row["drift_status"]), unsafe_allow_html=True)

        st.subheader("Population Stability Index by feature")
        status_domain = ["NO_DRIFT", "MODERATE_DRIFT", "SIGNIFICANT_DRIFT"]
        bars = alt.Chart(drift[["feature", "psi", "drift_status"]]).mark_bar().encode(
            x=alt.X("psi:Q", title="PSI"),
            y=alt.Y("feature:N", title=None),
            color=alt.Color(
                "drift_status:N",
                scale=alt.Scale(domain=status_domain, range=[GREEN, AMBER, RED]),
                legend=alt.Legend(title="Status"),
            ),
            tooltip=["feature", "psi", "drift_status"],
        )
        rules = alt.Chart(pd.DataFrame({"x": [0.10, 0.25]})).mark_rule(
            strokeDash=[6, 4], color=GREY
        ).encode(x="x:Q")
        st.altair_chart((bars + rules).properties(height=220), width="stretch")
        st.caption("Dashed lines: PSI 0.10 (moderate) and 0.25 (significant).")

        st.dataframe(
            drift.drop(columns=["timestamp"], errors="ignore"),
            hide_index=True,
            width="stretch",
        )
        with st.expander("How the drift decision works"):
            st.markdown(
                "- Reference window: first **1,000** live flows. Current window: latest **100**.\n"
                "- **PSI** < 0.10 stable, 0.10 to 0.25 moderate, above 0.25 significant.\n"
                "- **KS test** p-value below 0.05 confirms a distribution change.\n"
                "- Controlled-demo rows are excluded so they cannot contaminate the windows."
            )


def side(block_name):
    if not promo:
        return {}
    block = promo.get(block_name)
    if isinstance(block, dict):
        return block
    return {"f1": promo.get(f"{block_name}_f1")}


with tab_pipe:
    if not pipe:
        st.info("No pipeline run yet. Run:  python -m src.pipeline.run")
    else:
        c1, c2, c3, c4 = st.columns(4)
        _dd = ROOT / "logs" / "drift_detection.csv"
        moderate = []
        if _dd.exists():
            _d = pd.read_csv(_dd)
            moderate = _d.loc[_d["drift_status"] == "MODERATE_DRIFT", "feature"].tolist()
        if moderate:
            drift_label = "Moderate drift"
            drift_note = ", ".join(moderate) + " - below retrain threshold"
        else:
            drift_label = "No drift"
            drift_note = "all features stable"
        c1.markdown(stage("1 - Drift check", "Drift found" if pipe.get("drift_detected") else drift_label,
                          ", ".join(pipe.get("significant_features") or []) or drift_note),
                    unsafe_allow_html=True)
        c2.markdown(stage("2 - Retrain challenger", pipe.get("retraining_status", "-"),
                          "triggered" if pipe.get("retraining_triggered") else "not triggered"),
                    unsafe_allow_html=True)
        c3.markdown(stage("3 - Promotion gate", pipe.get("promotion_status", "-"),
                          "evaluated" if pipe.get("promotion_triggered") else "not evaluated"),
                    unsafe_allow_html=True)
        c4.markdown(stage("4 - Pipeline", pipe.get("pipeline_status", "-"),
                          f"{pipe.get('duration_seconds', 0):.1f} s - {pipe.get('timestamp', '')}"),
                    unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.subheader("Model promotion gate")
    if not promo:
        st.info("No promotion decision yet.")
    else:
        prod, cand = side("production"), side("candidate")
        st.markdown("Decision: " + pill(promo.get("promotion_status", "UNKNOWN")), unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        for col, key, label, inverse in [
            (m1, "f1", "F1 score", False),
            (m2, "recall", "Recall", False),
            (m3, "precision", "Precision", False),
            (m4, "false_positive_rate", "False-positive rate", True),
        ]:
            p, c = prod.get(key), cand.get(key)
            if p is None or c is None:
                continue
            col.metric(label, f"{c:.4f}", f"{c - p:+.4f} vs production",
                       delta_color="inverse" if inverse else "normal")
        for reason in promo.get("reasons") or []:
            st.warning(reason)
        thr = promo.get("thresholds")
        if thr:
            st.caption(
                f"Gate rules: F1 gain at least {thr.get('min_f1_improvement')}, "
                f"recall drop at most {thr.get('max_recall_drop')}, "
                f"false-positive-rate rise at most {thr.get('max_fpr_increase')}."
            )


with tab_models:
    cmp_df = read_csv(COMPARE_FILE)
    st.subheader("Model comparison (CICIDS2017 hold-out, 446,362 flows)")
    if cmp_df is None:
        st.info("Run:  python experiments/compare_models.py")
    else:
        long = cmp_df.melt("model", ["precision", "recall", "f1"], "metric", "score")
        chart = alt.Chart(long).mark_bar().encode(
            x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)),
            y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", legend=alt.Legend(title=None),
                scale=alt.Scale(domain=["precision", "recall", "f1"], range=[BLUE, AMBER, GREEN])),
            xOffset="metric:N",
            tooltip=["model", "metric", "score"],
        )
        st.altair_chart(chart.properties(height=320), width="stretch")
        st.dataframe(cmp_df, hide_index=True, width="stretch")
        st.caption("Random Forest is the deployed model: graded probabilities and simple integration.")

    sim = read_json(SIM_FILE)
    st.subheader("Drift-detector sensitivity (Monte-Carlo, 500 trials)")
    if not sim or "shift" not in sim:
        st.info("Run:  python experiments/drift_sensitivity_sim.py")
    else:
        sdf = pd.DataFrame(sim["shift"]).melt(
            "shift", ["NO_DRIFT", "MODERATE_DRIFT", "SIGNIFICANT_DRIFT"], "decision", "share"
        )
        line = alt.Chart(sdf).mark_line(point=True).encode(
            x=alt.X("shift:Q", title="Injected mean shift (log units)"),
            y=alt.Y("share:Q", title="Share of trials", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "decision:N",
                scale=alt.Scale(domain=["NO_DRIFT", "MODERATE_DRIFT", "SIGNIFICANT_DRIFT"], range=[GREEN, AMBER, RED]),
                legend=alt.Legend(title=None),
            ),
        )
        st.altair_chart(line.properties(height=300), width="stretch")

st.divider()
st.caption("NIDS MLOps - MSIT Delhi minor project - Akhil Singh, Aditya Gupta, Anuj Gupta")
