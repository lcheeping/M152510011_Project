"""Epic Cycle Time Risk Advisor: Streamlit user interface. The model and the risk rules are in advisor.py."""
from datetime import date
from html import escape
from pathlib import Path
from urllib.parse import quote

import altair as alt
import pandas as pd
import streamlit as st

import advisor as ad

HERE = Path(__file__).parent
GREEN, ORANGE, BERRY, INK = "#0A8276", "#F97414", "#9C216E", "#1D252D"
EXAMPLES = {
    "high": {"title": "Smart Gateway Rollout", "theme": "Enable Growth FE/BE", "department": "DEPT S", "count": 3,
             "start": date(2026, 12, 14), "target": date(2027, 6, 30)},
    "low": {"title": "Rapid Console Upgrade", "theme": "FE Digital Manufacturing", "department": "DEPT M", "count": 16,
            "start": date(2026, 12, 14), "target": date(2027, 3, 12)},
}
NAMES = {"Activation Year": "Start year", "Activation Month": "Start month", "Owner Epic Count": "Epics with the same owner",
         "Owner Department": "Department", "Strategic Theme": "Theme"}
EMPTY = {"title": "", "theme": "AF@BE", "department": "DEPT E", "count": 3, "start": date.today(), "target": None}

st.set_page_config(page_title="Epic Cycle Time Risk Advisor", page_icon=":material/timer:", layout="wide")
st.html(HERE / "style.css")


@st.cache_data
def load_data():
    return ad.load_epics(), ad.load_metrics()


@st.cache_resource(show_spinner="Training the model on the Closed Epics...")
def load_model():
    return ad.train(load_data()[0])


epics, metrics = load_data()
model = load_model()
themes, departments = (sorted(epics[c].unique()) for c in ad.CATEGORIES)
active = epics[epics["State"] == "Active"]
closed_count = int((epics["State"] == "Closed").sum())


# ------------------------------------------------------------------ building blocks
def cards(items):
    """items: (label, value, note, css class). A value that is a risk level becomes a pill."""
    html = ""
    for label, value, note, css in items:
        if value in (ad.HIGH, ad.LOW):
            value = f'<span class="pill big {css}">{value}</span>'
        size = " text" if len(str(value)) > 12 and "pill" not in str(value) else ""
        html += (f'<div class="card {css}"><div class="label">{label}</div><div class="value{size}">{value}</div>'
                 f'<div class="note">{note}</div></div>')
    st.html(f'<div class="cards-box"><div class="cards n{len(items)}">{html}</div></div>')


def scale(checks):
    """One bar per check. checks: (name, days, line)."""
    top = max(300, *(days * 1.15 for _, days, _ in checks))
    step = next(s for s in (50, 100, 200, 500, 1000) if top / s <= 7)
    top = step * -(-top // step)
    rows, spoken = "", []
    for name, days, line in checks:
        split = 100 * line / top
        place = min(max(100 * days / top, 4), 96)
        rows += (f'<div class="row"><div class="name">{name}</div><div class="track">'
                 f'<div class="zone low" style="width:{split:.2f}%">{ad.LOW}</div><div class="zone high" style="width:{100 - split:.2f}%">{ad.HIGH}</div>'
                 f'<div class="mark" style="left:{place:.2f}%">{days} days</div></div></div>')
        spoken.append(f"{name}: {days} days, {'High' if days >= line else 'Low'} Risk")
    ticks = "".join(f'<span style="left:{100 * t / top:.2f}%">{int(t)}</span>' for t in range(0, int(top) + 1, step))
    st.html(f'<div class="scale" role="img" aria-label="{"; ".join(spoken)}">{rows}<div class="ticks">{ticks}</div></div>')


def bar_chart(data, x, y, title, height, colour=alt.value(GREEN), text_format=".0f", domain=None, axis_format=".0f", ticks=None, tooltip=None):
    base = alt.Chart(data).encode(
        x=alt.X(f"{x}:Q", title=title, scale=alt.Scale(domain=domain) if domain else alt.Scale(), axis=alt.Axis(format=axis_format, grid=False, **({"values": ticks} if ticks else {}))),
        y=alt.Y(f"{y}:N", title=None, sort=None, axis=alt.Axis(labelLimit=260)), tooltip=tooltip or [y, x])
    return (base.mark_bar(cornerRadius=3).encode(color=colour)
            + base.mark_text(align="left", dx=5, color=INK, fontSize=13).encode(text=alt.Text(f"{x}:Q", format=text_format))).properties(height=height)


def one_epic(epic):
    row = pd.DataFrame({"Strategic Theme": [epic["theme"]], "Owner Department": [epic["department"]], "Owner Epic Count": [epic["count"]],
                        "Activation Date": [pd.Timestamp(epic["start"])], "Target Date": [pd.Timestamp(epic["target"]) if epic["target"] else pd.NaT]})
    return ad.add_dates(row)


def form_key(name):
    """The number changes each time the form is filled, so text that was typed but not submitted is cleared too."""
    return f"form_{name}_{st.session_state['form_number']}"


def fill_form(epic, show):
    st.session_state["form_number"] = st.session_state.get("form_number", 0) + 1
    for name, value in epic.items():
        st.session_state[form_key(name)] = value
    st.session_state["epic"] = epic if show else None
    st.session_state["problem"] = None


def submit_form():
    epic = {name: st.session_state[form_key(name)] for name in EMPTY}
    if epic["target"] and epic["target"] < epic["start"]:
        st.session_state["epic"], st.session_state["problem"] = None, "The target date is before the activation date. Please correct one of the two dates."
    else:
        st.session_state["epic"], st.session_state["problem"] = epic, None


if "form_number" not in st.session_state:
    fill_form(EMPTY, show=False)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("##### Quick start")
    st.caption("Load a worked example, or enter your own Epic and press **Predict risk**.")
    st.button("High-risk example: 198-day plan, owner with 3 Epics", on_click=fill_form, args=(EXAMPLES["high"], True), width="stretch")
    st.button("Low-risk example: 88-day plan, owner with 16 Epics", on_click=fill_form, args=(EXAMPLES["low"], True), width="stretch")
    st.button("Reset form", on_click=fill_form, args=(EMPTY, False), width="stretch")
    st.divider()

    st.markdown("##### Risk levels")
    legend = st.container()
    line = st.segmented_control("Alert line for the prediction", ad.ALERT_LINES, default=ad.ALERT_LINES[0], required=True,
                                format_func=lambda days: f"{days} days")
    legend.html(f'<div class="legend"><div><span class="pill high">{ad.HIGH}</span><br>The plan is {ad.TARGET} days or more, <b>or</b> the prediction is {line} days or more.</div>'
                f'<div><span class="pill low">{ad.LOW}</span><br>Both are under their line.</div></div>')
    result = metrics["alert_lines"][str(line)]
    st.caption(f"In the test, this line caught {result['tp']} of {result['tp'] + result['fn']} long Epics, "
               f"with {result['fp'] or 'no'} false alarms.")

# ------------------------------------------------------------------ page
st.html('<div class="banner"><h1>Epic Cycle Time Risk Advisor</h1>'
        f'<p>Check an Epic before it starts, see why it is at risk, and act before it passes {ad.TARGET} days.</p></div>')
tab_one, tab_file, tab_kpi, tab_about = st.tabs(["Predict one Epic", "Score a file of Epics", "KPI monitor", "About the model"])

# ------------------------------------------------------------------ 1. one epic
with tab_one:
    with st.form("epic_form"):
        st.markdown("#### 1. Describe the Epic")
        st.text_input("Epic title (for your record, not used by the model)", key=form_key("title"), max_chars=80)
        a, b, c = st.columns(3)
        a.selectbox("Strategic theme", themes, key=form_key("theme"))
        b.selectbox("Owner department", departments, key=form_key("department"))
        c.number_input("Epics with the same owner", min_value=1, max_value=60, step=1, key=form_key("count"),
                       help="Count all Epics of this owner in the portfolio, Active and Closed, including this one.")
        st.markdown("#### 2. Plan the dates")
        a, b, c = st.columns(3)
        a.date_input("Activation date", key=form_key("start"), format="DD/MM/YYYY", min_value=epics["Activation Date"].min().date(), max_value=date(2029, 12, 31))
        b.date_input("Target date (optional)", key=form_key("target"), format="DD/MM/YYYY", min_value=epics["Activation Date"].min().date(), max_value=date(2031, 12, 31))
        c.caption("No target date yet? Leave it empty. The app then shows the latest date that stays "
                  f"under {ad.TARGET} days.")
        st.form_submit_button("Predict risk", type="primary", width="stretch", on_click=submit_form)

    if st.session_state["problem"]:
        st.error(st.session_state["problem"])

    epic = st.session_state["epic"]
    if epic:
        row = one_epic(epic)
        prediction = int(ad.predict(model, row)[0])
        plan = (epic["target"] - epic["start"]).days if epic["target"] else None
        verdict = ad.assess(plan, prediction, line, epic["start"])
        css = "high" if verdict["level"] == ad.HIGH else "low"

        st.markdown("### Result")
        title = f"**{epic['title']}**: " if epic["title"].strip() else ""
        st.markdown(f"{title}{epic['theme']}, {epic['department']}, starts {ad.show_date(epic['start'])}")
        if plan is None:
            plan_card = ("Your plan", "No target date", "Only the prediction is checked", "low")
        else:
            gap = plan - ad.TARGET
            plan_card = ("Your plan", f"{plan} days", f"{gap} days over the {ad.TARGET}-day target" if gap > 0 else f"At the {ad.TARGET}-day target" if gap == 0
                         else f"{-gap} days under the {ad.TARGET}-day target", "high" if gap >= 0 else "low")
        cards([plan_card,
               ("Model prediction", f"{prediction} days", f"Alert line: {line} days", "high" if prediction >= line else "low"),
               ("Risk level", verdict["level"], verdict["reason"], css),
               ("Screening decision", verdict["decision"], "The owner decides", css)])
        if epic["start"].year > int(epics["Activation Year"].max()):
            st.warning(f"The model has not seen Epics that start after {int(epics['Activation Year'].max())}. For this date it repeats the pattern of "
                       f"{epic['start']:%B} {int(epics['Activation Year'].max())}. Trust the plan check first, and retrain the model when newer Epics close.")

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Where this Epic sits on the risk scale**")
            checks = [(f"Your plan, against the {ad.TARGET}-day target", plan, ad.TARGET)] if plan is not None else []
            scale(checks + [(f"Model prediction, against the {line}-day alert line", prediction, line)])
            mail = ""
            if css == "high":
                name = epic["title"].strip() or "this Epic"
                body = (f"Hello,\n\nPlease review {name} before work starts.\n\nRisk level: {verdict['level']}\nReason: {verdict['reason']}\n"
                        f"Plan: {f'{plan} days' if plan is not None else 'no target date yet'}\nModel prediction: {prediction} days\n\n{verdict['action']}\n")
                mail = f'<br><a href="mailto:?subject={quote(f"Epic risk alert: {name}")}&body={quote(body)}">Write an alert e-mail to the owner</a>'
            st.html(f'<div class="advice {css}"><b>Suggested action ({verdict["level"]}).</b> {escape(verdict["action"])}{mail}</div>')
        with right:
            average, moves = ad.explain(model, row)
            given = {"Activation Year": epic["start"].year, "Activation Month": f"{epic['start']:%b}", "Owner Epic Count": epic["count"],
                     "Owner Department": epic["department"], "Strategic Theme": epic["theme"]}
            why = moves.rename({name: f"{NAMES[name]} [{value}]" for name, value in given.items()}).rename_axis("Input").reset_index(name="Days").sort_values("Days", key=abs, ascending=False)
            why["Effect"] = why["Days"].map(lambda d: "Adds days" if d > 0 else "Removes days")
            why["Label"] = why["Days"].map(lambda d: f"{d:+.0f}".replace("-0", "0").replace("+0", "0"))
            st.markdown("**Why the model gave this prediction**")
            reach = max(60, why["Days"].abs().max() * 1.6)  # leaves room for the number beside the longest bar
            base = alt.Chart(why).encode(y=alt.Y("Input:N", sort=None, title=None, axis=alt.Axis(labelLimit=230)),
                                         x=alt.X("Days:Q", title="Effect (days)", scale=alt.Scale(domain=[-reach, reach])),
                                         tooltip=["Input", alt.Tooltip("Days:Q", format="+.1f"), "Effect"])
            chart = (base.mark_bar(cornerRadius=3).encode(color=alt.Color("Effect:N", scale=alt.Scale(domain=["Adds days", "Removes days"], range=[ORANGE, GREEN]), legend=None))
                     + base.transform_filter("datum.Days >= 0").mark_text(align="left", dx=5, fontSize=13, color=INK).encode(text="Label")
                     + base.transform_filter("datum.Days < 0").mark_text(align="right", dx=-5, fontSize=13, color=INK).encode(text="Label")
                     + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK).encode(x="x:Q")).properties(height=290)
            st.altair_chart(chart, width="stretch")
            st.caption(f"The model starts from the average Closed Epic, {average:.0f} days. Orange adds days and green removes days, which gives {prediction} days here. "
                       "Start year and month show a time trend, not a cause.")

        with st.expander("See the five most similar Closed Epics"):
            near = ad.similar_epics(model, epics, row)[["Epic", "Strategic Theme", "Owner Department", "Activation Date", "Plan (days)"]]
            st.dataframe(near.rename(columns={"Plan (days)": "Cycle time (days)"}), hide_index=True, width="stretch",
                         column_config={"Activation Date": st.column_config.DateColumn(format="D MMM YYYY")})
            record = epics[epics["Strategic Theme"] == epic["theme"]]["Plan (days)"]
            st.caption(f"Theme record: {(record >= ad.TARGET).mean():.0%} of the {len(record)} {epic['theme']} Epics have a cycle time of {ad.TARGET} days or more. "
                       f"The median is {record.median():.0f} days.")

# ------------------------------------------------------------------ 2. many epics
with tab_file:
    st.markdown("#### Score many Epics at once")
    left, right = st.columns([2, 1], gap="large", vertical_alignment="center")
    upload = left.file_uploader("Upload a CSV or Excel file with one row per Epic", type=["csv", "xlsx"], max_upload_size=5)
    template = pd.DataFrame({"Epic": ["Example Epic A", "Example Epic B"], "Strategic Theme": ["OneSAP", "FE Digital Manufacturing"], "Owner Department": ["DEPT S", "DEPT M"],
                             "Owner Epic Count": [3, 16], "Activation Date": ["2026-12-14", "2026-12-14"], "Target Date": ["2027-06-30", "2027-03-12"]})
    right.caption("Dates can be YYYY-MM-DD or DD/MM/YYYY. The target date is optional.")
    right.download_button("Download the template", template.to_csv(index=False), "epic_template.csv", "text/csv", icon=":material/download:")

    table, source = active, f"the {len(active)} Active Epics of this project"
    if upload:
        try:
            table, notes = ad.read_file(upload, upload.name, {c: set(epics[c]) for c in ad.CATEGORIES})
            source = upload.name
            for note in notes:
                st.warning(note)
        except ad.FileProblem as problem:
            st.error(str(problem))
            table = table.iloc[0:0]
        except Exception:
            st.error("This file could not be read. Please save it as CSV or XLSX and try again.")
            table = table.iloc[0:0]
    if len(table):
        scored = ad.score(model, table, line)
        high = int((scored["Risk level"] == ad.HIGH).sum())
        st.markdown(f"Showing **{source}**.")
        cards([("Epics scored", len(scored), "One row per Epic", "low"), (ad.HIGH, ad.count_epics(high), f"{high / len(scored):.0%} of the list", "high"),
               (ad.LOW, ad.count_epics(len(scored) - high), f"{1 - high / len(scored):.0%} of the list", "low")])
        pick = st.segmented_control("Show", ["All", ad.HIGH, ad.LOW], default="All", required=True)
        view = scored if pick == "All" else scored[scored["Risk level"] == pick]
        view = view[["Epic", "Risk level", "Reason", "Plan (days)", "Prediction (days)", "Strategic Theme", "Owner Department", "Activation Date", "Target Date"]]
        paint = {ad.HIGH: "background-color: #FDEEE2; color: #8A3906; font-weight: 700", ad.LOW: "background-color: #E6F3F1; color: #064E47; font-weight: 700"}
        st.dataframe(view.style.map(paint.get, subset=["Risk level"]), hide_index=True, width="stretch", height=430,
                     column_config={"Epic": st.column_config.TextColumn(pinned=True), "Activation Date": st.column_config.DateColumn(format="D MMM YYYY"),
                                    "Target Date": st.column_config.DateColumn(format="D MMM YYYY")})
        st.download_button("Download the result", view.to_csv(index=False, date_format="%Y-%m-%d"), "epic_risk_result.csv", "text/csv", icon=":material/download:")

# ------------------------------------------------------------------ 3. KPI monitor
with tab_kpi:
    st.markdown("#### How the portfolio is doing")
    a, b, c, d = st.columns(4)
    chosen = {
        "Strategic Theme": a.multiselect("Strategic theme", themes, placeholder="All themes"),
        "Owner Department": b.multiselect("Owner department", departments, placeholder="All departments"),
        "Activation Year": c.multiselect("Start year", sorted(epics["Activation Year"].unique()), placeholder="All years"),
        "State": d.multiselect("State", ["Active", "Closed"], placeholder="Active and Closed"),
    }
    view = epics
    for column, values in chosen.items():
        if values:
            view = view[view[column].isin(values)]
    if view.empty:
        st.info("No Epic matches these filters. Remove one of them.")
    else:
        days = view["Plan (days)"]
        long = (days >= ad.TARGET).mean()
        cards([("Epics in scope", len(view), "With a cycle time", "low"), (f"Meeting the {ad.TARGET}-day target", f"{1 - long:.0%}", ad.count_epics(int((days < ad.TARGET).sum())), "low"),
               (f"At {ad.TARGET} days or more", f"{long:.0%}", ad.count_epics(int((days >= ad.TARGET).sum())), "high"),
               ("Median cycle time", f"{days.median():.0f} days", "Target date minus activation date", "high" if days.median() >= ad.TARGET else "low")])
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Median cycle time by start quarter**")
            quarter = view.assign(Quarter=view["Activation Date"].dt.year.astype(str) + " Q" + view["Activation Date"].dt.quarter.astype(str))
            quarter = quarter.groupby("Quarter")["Plan (days)"].agg(Median="median", Epics="size").reset_index()
            trend = alt.Chart(quarter).mark_line(color=GREEN, strokeWidth=3, point=alt.OverlayMarkDef(color=GREEN, size=60)).encode(
                x=alt.X("Quarter:N", title=None, axis=alt.Axis(labelAngle=-45)), y=alt.Y("Median:Q", title="Days", scale=alt.Scale(zero=True)),
                tooltip=["Quarter", alt.Tooltip("Median:Q", title="Median days", format=".0f"), "Epics"])
            goal = alt.Chart(pd.DataFrame({"y": [ad.TARGET], "text": [f"Target: {ad.TARGET} days"]}))
            st.altair_chart((trend + goal.mark_rule(color=BERRY, strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
                             + goal.mark_text(color=BERRY, align="left", dx=4, dy=-9, fontSize=13, fontWeight="bold").encode(y="y:Q", x=alt.value(0), text="text")).properties(height=360), width="stretch")
        with right:
            st.markdown(f"**Share of Epics at {ad.TARGET} days or more, by theme**")
            theme = view.assign(long=view["Plan (days)"] >= ad.TARGET).groupby("Strategic Theme")["long"].agg(Share="mean", Epics="size").reset_index()
            theme = theme.sort_values("Share", ascending=False)
            theme["Compared"] = theme["Share"].map(lambda s: "Above the overall share" if s > long else "At or below it")
            colour = alt.Color("Compared:N", scale=alt.Scale(domain=["Above the overall share", "At or below it"], range=[ORANGE, GREEN]), legend=None)
            st.altair_chart(bar_chart(theme, "Share", "Strategic Theme", None, 360, colour, ".0%", [0, 1.25], ".0%", [0, 0.5, 1],
                                      ["Strategic Theme", alt.Tooltip("Share:Q", format=".0%"), "Epics"]), width="stretch")
            st.caption(f"Orange: above the overall share of {long:.0%}. Green: at or below it.")
        st.caption("Cycle time is the planned duration: target date minus activation date. Many Epics that started in 2026 are still Active.")

# ------------------------------------------------------------------ 4. about
with tab_about:
    test, cross = metrics["test"], metrics["cross_validation"]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"""
#### How it works
The model is a Random Forest. Its 400 decision trees learned from {closed_count} Closed Epics.

Each tree asks yes/no questions, such as "Did it start before 2026?", until it reaches a small group of similar past Epics. Its guess is the average cycle time of that group. The prediction is the average of all 400 guesses.

It uses five inputs that are known on day one: theme, department, start year, start month and the number of Epics with the same owner.
""")
        st.markdown("#### What it uses most")
        weight = pd.DataFrame([(NAMES[name], days) for name, days in metrics["importance_days"].items()], columns=["Input", "Days"])
        st.altair_chart(bar_chart(weight, "Days", "Input", "Extra error (days)", 220, text_format=".1f", domain=[-4, 62]), width="stretch")
        st.caption("The bar shows how much the error grows when the values of one input are mixed up. A longer bar means the model relies on it more.")
        st.markdown("**Start year is a time trend, not a cause.** Planned cycle time fell sharply from late 2025, and the data does not record why. "
                    "The model uses the year as a stand-in for that change.")
    with right:
        st.markdown("#### How accurate it is")
        pm = lambda part, key, digits: f"{cross[part][key]['mean']:.{digits}f} ± {cross[part][key]['std']:.{digits}f}"
        st.table(pd.DataFrame({
            "Measure": ["Average error, MAE (days)", "RMSE (days)", "R²"],
            f"Test: {len(active)} Active Epics": [f"{test['model']['mae']:.1f}", f"{test['model']['rmse']:.1f}", f"{test['model']['r2']:.2f}"],
            "Simple median guess": [f"{test['baseline']['mae']:.1f}", f"{test['baseline']['rmse']:.1f}", f"{test['baseline']['r2']:.2f}"],
            "Five-fold check on Closed": [pm("model", "mae", 1), pm("model", "rmse", 1), pm("model", "r2", 2)]}).set_index("Measure"))
        st.markdown(f"""
#### Why it warns at 100 days
The model learns from Closed Epics, and these are shorter than Active Epics from the same period. So it predicts Active Epics {-test['model']['bias']:.0f} days too short on average, and a lower alert line warns earlier. The 100-day line was chosen after the test, so confirm it on new Epics.
""")
        st.table(pd.DataFrame([{"Alert line": f"{k} days", "Long Epics caught": f"{v['tp']} of {v['tp'] + v['fn']}", "Missed": str(v["fn"]), "False alarms": f"{v['fp']} of {v['fp'] + v['tn']}"}
                               for k, v in metrics["alert_lines"].items()]).set_index("Alert line"))
    st.markdown(f"""
#### Limits
- **It is an early screen, not an exact date.** The average error is {test['model']['mae']:.0f} days, and it is larger for long Epics.
- **It does not know the scope or the team size,** so it cannot see why an Epic is long.
- **It has only seen Epics that started up to {ad.show_date(epics.loc[epics['State'] == 'Closed', 'Activation Date'].max())}.** Retrain it when newer Epics close.
- **Cycle time is the planned duration,** not the actual delivery time.
- **It supports a decision about an Epic.** Do not use it to rate people or teams.

Epic titles are synthetic and departments are coded.
""")
