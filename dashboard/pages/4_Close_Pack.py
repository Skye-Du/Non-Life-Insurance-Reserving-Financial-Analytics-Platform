"""Year-end reserve close pack with AI-drafted commentary and human sign-off."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reserving_platform.close import commentary as cm
from reserving_platform.close.pack import build_close_pack, save_close_pack
from reserving_platform.config import get_settings
from reserving_platform.database.connection import query
from reserving_platform.reporting import kpis

from common import CATEGORICAL, COLORS, PLOT_LAYOUT, feedback_form, page_help

st.set_page_config(page_title="Close Pack", layout="wide")
st.title("Year-end Reserve Close Pack")
page_help("Year-end Reserve Close Pack")
feedback_form("Year-end Reserve Close Pack")

settings = get_settings()
# A close needs model results at the prior year-end for actual vs expected
years = [v + 1 for v in kpis.valuation_years() if v + 1 <= settings["etl"]["valuation_year"]]
year = st.sidebar.selectbox("Close year", sorted(years, reverse=True))
names = kpis.lines_of_business().set_index("lob").lob_name


def load(table: str) -> pd.DataFrame:
    try:
        return query(f"SELECT * FROM {table} WHERE close_year = {int(year)}")
    except Exception:
        return pd.DataFrame()


roll = load("close_rollforward")
if roll.empty:
    st.info(f"No close pack for {year} yet.")
    if st.button(f"Build {year} close pack", type="primary"):
        with st.spinner("Building close pack..."):
            save_close_pack(build_close_pack(year))
        st.rerun()
    st.stop()

ave, mvb, exc = load("close_ave"), load("close_model_vs_booked"), load("close_exceptions")
ind = roll[roll.level == "industry"].assign(line=lambda d: d.lob.map(names)).sort_values("line")
st.caption(f"Booked reserves (case + IBNR, net, USD thousands) for all modelled companies, rolled forward from "
           f"31 Dec {year - 1} to 31 Dec {year}. Uses only data known at the close; no hindsight.")

# --------------------------------------------------------------------------- headline figures
tot = ind[["opening_reserve", "paid_on_prior_years", "prior_year_development", "new_ay_reserve",
           "closing_reserve"]].sum()
c = st.columns(4)
c[0].metric("Opening reserve", cm.money(tot.opening_reserve))
c[1].metric("Closing reserve", cm.money(tot.closing_reserve),
            delta=cm.pct(tot.closing_reserve / tot.opening_reserve - 1, signed=True), delta_color="off")
c[2].metric("Prior-year development", cm.money(tot.prior_year_development),
            delta=f"{tot.prior_year_development / tot.opening_reserve:+.1%} of opening", delta_color="inverse",
            help="Change in booked incurred on earlier accident years. Negative = favourable (release).")
c[3].metric("Exceptions", f"{len(exc)}", delta=f"{(exc.severity == 'high').sum()} high", delta_color="off")

overview, ave_tab, models_tab, exc_tab, ai_tab = st.tabs(
    ["Reserve roll-forward", "Actual vs expected", "Model vs booked", "Exceptions", "AI commentary"])

# --------------------------------------------------------------------------- roll-forward
with overview:
    choice = st.selectbox("Line of business", ["All lines"] + list(ind.line))
    r = tot if choice == "All lines" else ind[ind.line == choice].iloc[0]
    steps = [("Opening reserve", r.opening_reserve, "absolute"),
             ("Paid on prior years", -r.paid_on_prior_years, "relative"),
             ("Prior-year development", r.prior_year_development, "relative"),
             ("New accident year", r.new_ay_reserve, "relative"),
             ("Closing reserve", r.closing_reserve, "total")]
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=[s[1] for s in steps], measure=[s[2] for s in steps],
        text=[cm.money(s[1]) for s in steps], textposition="outside",
        increasing=dict(marker=dict(color=CATEGORICAL[1])), decreasing=dict(marker=dict(color=CATEGORICAL[2])),
        totals=dict(marker=dict(color=CATEGORICAL[0])), connector=dict(line=dict(color="#c8c8c8", width=1)),
        hovertemplate="%{x}: %{y:,.0f}k<extra></extra>"))
    fig.update_layout(yaxis_title="USD 000s", showlegend=False, height=420,
                      **{**PLOT_LAYOUT, "hovermode": "closest"})
    st.subheader(f"Booked reserve roll-forward {year - 1} to {year} - {choice}")
    st.caption("Opening - paid on prior accident years + prior-year development + reserve on the new accident "
               "year = closing. Orange adds to the reserve, aqua reduces it.")
    st.plotly_chart(fig, width="stretch")

    cols = ["line", "opening_reserve", "paid_on_prior_years", "prior_year_development", "pyd_pct_opening",
            "new_ay_reserve", "new_ay_loss_ratio", "closing_reserve", "reserve_change_pct"]
    st.dataframe(ind[cols].style.format({c: "{:,.0f}" for c in cols if c.endswith(("reserve", "years",
                                                                                      "development"))}
                                        | {"pyd_pct_opening": "{:+.1%}", "new_ay_loss_ratio": "{:.1%}",
                                           "reserve_change_pct": "{:+.1%}"}),
                 width="stretch", hide_index=True)

# --------------------------------------------------------------------------- actual vs expected
with ave_tab:
    a = ave[ave.level == "industry"].assign(line=lambda d: d.lob.map(names)).sort_values("line")
    fig = go.Figure()
    for i, vt in enumerate(["paid", "incurred"]):
        d = a[a.value_type == vt]
        fig.add_bar(y=d.line, x=d.ae_ratio, name=vt.title(), orientation="h", marker_color=CATEGORICAL[i],
                    hovertemplate="A/E %{x:.2f}<extra></extra>")
    fig.add_vline(x=1, line_color=COLORS["actual"], line_dash="dot", annotation_text="As expected",
                  annotation_position="top")
    fig.update_layout(barmode="group", bargap=0.3, xaxis_title="Actual / expected development in the year",
                      **{**PLOT_LAYOUT, "hovermode": "y unified"})
    st.subheader(f"Actual vs expected development in {year}")
    st.caption(f"Expected = one year of development from the chain ladder fitted at 31 Dec {year - 1}. "
               "Above one = more development than expected. The oldest accident year is excluded "
               "(no factor beyond the prior triangle's last age).")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(a[["line", "value_type", "expected_in_year", "actual_in_year", "actual_minus_expected",
                    "ae_ratio"]].style.format({"expected_in_year": "{:,.0f}", "actual_in_year": "{:,.0f}",
                                               "actual_minus_expected": "{:+,.0f}", "ae_ratio": "{:.2f}"}),
                 width="stretch", hide_index=True)

# --------------------------------------------------------------------------- model vs booked
with models_tab:
    m = mvb[mvb.level == "industry"].assign(line=lambda d: d.lob.map(names)).sort_values("line")
    st.subheader(f"Booked reserve vs model indications at 31 Dec {year}")
    st.caption("Model reserves are paid-basis projections without a tail factor, so they understate "
               "long-tailed lines. Booked below all three models is flagged as an exception.")
    cols = ["line", "booked_reserve", "cl_reserve", "bf_reserve", "cc_reserve", "booked_vs_cl_pct"]
    st.dataframe(m[cols].style.format({c: "{:,.0f}" for c in cols[1:-1]} | {"booked_vs_cl_pct": "{:+.1%}"}),
                 width="stretch", hide_index=True)

# --------------------------------------------------------------------------- exceptions
with exc_tab:
    f = st.columns(3)
    sev = f[0].multiselect("Severity", ["high", "medium", "low"], default=["high", "medium"])
    lvl = f[1].multiselect("Level", ["industry", "company"], default=["industry", "company"])
    rules = f[2].multiselect("Rule", sorted(exc.rule.unique()), default=sorted(exc.rule.unique()))
    companies = query("SELECT lob, grcode, company_name FROM dim_company")
    e = (exc[exc.severity.isin(sev) & exc.level.isin(lvl) & exc.rule.isin(rules)]
         .merge(companies, on=["lob", "grcode"], how="left")
         .assign(line=lambda d: d.lob.map(names), company=lambda d: d.company_name.fillna("All companies")))
    st.caption(f"{len(e)} of {len(exc)} exceptions shown. Company rules apply only above an opening reserve of "
               f"{cm.money(settings['close']['materiality_reserve'])}; thresholds are in config/settings.yaml.")
    st.dataframe(e[["severity", "rule", "line", "company", "message", "exception_id"]],
                 width="stretch", hide_index=True, height=480)

# --------------------------------------------------------------------------- AI commentary
with ai_tab:
    st.subheader("AI-drafted close commentary")
    st.caption("Drafted by Claude from the close-pack figures above. Every number is inserted from the data "
               "(Claude cites figures by key and never types them), checked automatically, and the draft "
               "needs a named reviewer's approval before use.")
    rec = cm.latest_commentary(year)

    if st.button("Generate new draft", help="Calls the Anthropic API (needs ANTHROPIC_API_KEY)."):
        pack = {"close_rollforward": roll, "close_ave": ave, "close_model_vs_booked": mvb, "close_exceptions": exc}
        with st.spinner("Drafting commentary with Claude..."):
            try:
                cm.generate_commentary(pack)
                st.rerun()
            except cm.CommentaryError as err:
                st.error(str(err))
            except ImportError:
                st.error("The anthropic package is not installed: run `make install`.")

    if rec is None:
        st.info(f"No commentary for {year} yet. Generate one here or run `make close-ai`.")
        st.stop()

    status = rec.status
    badge = {"draft": ":orange[DRAFT - awaiting review]", "approved": ":green[APPROVED]",
             "failed_validation": ":red[FAILED VALIDATION - do not use]"}[status]
    st.markdown(f"**Status:** {badge}")
    meta = f"{rec.model} | created {rec.created_at} UTC | {rec.attempts} attempt(s) | " \
           f"{rec.input_tokens:,} input / {rec.output_tokens:,} output tokens"
    if status == "approved":
        meta += f" | approved by {rec.reviewer} at {rec.reviewed_at} UTC"
    st.caption(meta)
    errors = json.loads(rec.validation_errors)
    if errors:
        st.error("Validation problems:\n\n" + "\n".join(f"- {e}" for e in errors))

    text = json.loads(rec.rendered_json)
    md = lambda s: s.replace("$", r"\$")     # noqa: E731  (a pair of $ would render as LaTeX)
    with st.container(border=True):
        st.markdown(f"#### {md(text['headline'])}")
        st.markdown(md(text["overview"]))
        for ln in text["lines"]:
            st.markdown(f"**{names.get(ln['lob'], ln['lob'])}.** {md(ln['commentary'])}")
        st.markdown(f"**Exceptions.** {md(text['exceptions'])}")
        st.markdown("**Questions for the reserving committee**")
        for q in text["questions_for_review"]:
            st.markdown(f"- {md(q)}")

    if status == "draft":
        with st.form("approve"):
            reviewer = st.text_input("Reviewer name")
            confirm = st.checkbox("I have checked this commentary against the close pack")
            if st.form_submit_button("Approve commentary", type="primary"):
                if not confirm:
                    st.warning("Tick the confirmation box to approve.")
                else:
                    try:
                        cm.approve_commentary(rec.commentary_id, reviewer)
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))

    with st.expander("Facts given to Claude"):
        facts = json.loads(rec.facts_json)
        st.dataframe(pd.DataFrame([{"key": k, **v} for k, v in facts.items()]), width="stretch", hide_index=True)
