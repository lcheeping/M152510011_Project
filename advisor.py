"""Model and risk rules for the Epic Cycle Time Risk Advisor. No user interface code here."""
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path(__file__).parent / "data"
TARGET = 150  # a plan of this many days or more is High Risk
ALERT_LINES = (100, 150)  # a prediction at or over the chosen line is High Risk
HIGH, LOW = "High Risk", "Low Risk"

CATEGORIES = ["Strategic Theme", "Owner Department"]
NUMBERS = ["Activation Year", "Activation Month", "Owner Epic Count"]
FEATURES = CATEGORIES + NUMBERS

# Other column names that are accepted in an uploaded file
ALIASES = {
    "title": "Epic", "epic title": "Epic", "theme": "Strategic Theme", "department": "Owner Department",
    "activation date (final)": "Activation Date", "start date": "Activation Date",
    "owner": "Owner", "user name": "Owner", "owner epics": "Owner Epic Count",
}


class FileProblem(Exception):
    """The uploaded file can be read, but it cannot be scored. The text is shown to the user."""


def add_dates(epics):
    epics = epics.copy()
    epics["Activation Year"] = epics["Activation Date"].dt.year
    epics["Activation Month"] = epics["Activation Date"].dt.month
    epics["Plan (days)"] = (epics["Target Date"] - epics["Activation Date"]).dt.days
    return epics


def to_dates(values):
    """Reads YYYY-MM-DD first, then DD/MM/YYYY, so day and month are never swapped."""
    iso = pd.to_datetime(values, errors="coerce", format="ISO8601")
    return iso.fillna(pd.to_datetime(values.where(iso.isna()), errors="coerce", format="mixed", dayfirst=True))


def count_epics(number):
    return f"{number} Epic" if number == 1 else f"{number} Epics"


def show_date(day):
    return f"{day.day} {day:%b %Y}"


def load_epics():
    return add_dates(pd.read_csv(DATA / "epics.csv", parse_dates=["Activation Date", "Target Date"]))


def load_metrics():
    return json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))


def train(epics):
    """Same Random Forest as in the report: 400 trees, trained on the Closed epics only."""
    closed = epics[epics["State"] == "Closed"]
    encode = ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
                                ("number", "passthrough", NUMBERS)])
    forest = RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=42, n_jobs=-1)
    model = Pipeline([("encode", encode), ("forest", forest)]).fit(closed[FEATURES], closed["Plan (days)"])
    return model.set_params(forest__n_jobs=1)  # one thread is faster for single predictions


def predict(model, epics):
    """Predicted cycle time in whole days, so the number on screen is the number that is judged."""
    return model.predict(epics[FEATURES]).round().astype(int)


def explain(model, epic):
    """Days that each input adds or removes, starting from the average closed epic.

    Every tree starts at the average and each yes/no question moves the guess up or down.
    The moves are added per input and averaged over all trees, so they sum to the prediction.
    """
    encode, forest = model.named_steps["encode"], model.named_steps["forest"]
    x = encode.transform(epic[FEATURES])
    x = np.asarray(x.todense() if hasattr(x, "todense") else x)[0]
    moves, start = np.zeros(len(x)), 0.0
    for estimator in forest.estimators_:
        tree, node = estimator.tree_, 0
        guess = tree.value[:, 0, 0]
        start += guess[0]
        while tree.children_left[node] != -1:
            column = tree.feature[node]
            goes_left = x[column] <= tree.threshold[node]
            child = tree.children_left[node] if goes_left else tree.children_right[node]
            moves[column] += guess[child] - guess[node]
            node = child
    names = [name.split("__", 1)[1] for name in encode.get_feature_names_out()]
    source = [next(f for f in FEATURES if name == f or name.startswith(f + "_")) for name in names]
    trees = len(forest.estimators_)
    return start / trees, pd.Series(moves / trees, index=source).groupby(level=0).sum()


def similar_epics(model, epics, epic, count=5):
    """Closed epics that most often end in the same tree groups as this epic."""
    encode, forest = model.named_steps["encode"], model.named_steps["forest"]
    closed = epics[epics["State"] == "Closed"]
    same = forest.apply(encode.transform(closed[FEATURES])) == forest.apply(encode.transform(epic[FEATURES]))[0]
    weight = (same / same.sum(axis=0)).mean(axis=1)
    return closed.assign(weight=weight).nlargest(count, "weight")


def is_high(plan, prediction, line):
    """Two checks, one result. The plan can be missing when no target date is set."""
    return bool(pd.notna(plan) and plan >= TARGET), bool(prediction >= line)


def reason(plan, prediction, line):
    plan_high, model_high = is_high(plan, prediction, line)
    if plan_high and model_high:
        return "Plan and prediction are over the line"
    if plan_high:
        return f"Plan is {TARGET} days or more"
    if model_high:
        return f"Prediction is {line} days or more"
    return "Prediction is under the line" if pd.isna(plan) else "Plan and prediction are under the line"


def assess(plan, prediction, line, start):
    """Risk level, decision and advice for one epic."""
    plan_high, model_high = is_high(plan, prediction, line)
    latest = show_date(start + timedelta(days=TARGET - 1))
    keep_under = f"To stay under {TARGET} days, set the target date to {latest} or earlier."
    if plan_high and model_high:
        decision = "Review before start"
        action = ("Review the scope with the owner before work starts. Look for parts that deliver value on their own, "
                  f"and do not split the Epic only to meet the KPI. {keep_under}")
    elif plan_high:
        decision = "Review the target date"
        action = f"The model expects a shorter Epic. Ask the owner why this one needs {plan} days. {keep_under}"
    elif model_high and pd.isna(plan):
        decision = "Agree the scope first"
        action = f"The model warns early. Agree the scope with the owner before you set the target date. {keep_under}"
    elif model_high:
        decision = "Confirm the scope"
        gap = f" It is {prediction - plan} days shorter than the prediction." if prediction > plan else ""
        action = (f"The plan meets the target, but the model warns early.{gap} "
                  "Confirm that the scope fits the plan, and agree an early checkpoint with the owner.")
    elif pd.isna(plan):
        decision, action = "Set the target date", keep_under
    else:
        decision = "Start as planned"
        action = "Start as planned. Check the Epic again if the scope or the target date changes."
    return {"level": HIGH if plan_high or model_high else LOW, "reason": reason(plan, prediction, line),
            "decision": decision, "action": action}


def score(model, epics, line):
    """Risk level for many epics, longest plans first within each level."""
    out = epics.assign(**{"Prediction (days)": predict(model, epics)})
    pairs = list(zip(out["Plan (days)"], out["Prediction (days)"]))
    out["Risk level"] = [HIGH if any(is_high(p, q, line)) else LOW for p, q in pairs]
    out["Reason"] = [reason(p, q, line) for p, q in pairs]
    out["Plan (days)"] = out["Plan (days)"].astype("Int64")
    return out.sort_values(["Risk level", "Plan (days)"], ascending=[True, False]).reset_index(drop=True)


def read_file(file, name, known):
    """Read an uploaded CSV or Excel file. Returns the usable epics and a list of messages about the rest."""
    raw = pd.read_excel(file) if name.lower().endswith("xlsx") else pd.read_csv(file)
    raw = raw.rename(columns={c: ALIASES.get(str(c).strip().lower(), str(c).strip()) for c in raw.columns})
    proper = {c.lower(): c for c in ["Epic", "Target Date", "Activation Date", *CATEGORIES, "Owner Epic Count"]}
    raw = raw.rename(columns={c: proper.get(c.lower(), c) for c in raw.columns})
    missing = [c for c in ["Strategic Theme", "Owner Department", "Activation Date"] if c not in raw]
    if "Owner Epic Count" not in raw and "Owner" not in raw:
        missing.append("Owner Epic Count (or an Owner column)")
    if missing:
        raise FileProblem("The file has no column for: " + ", ".join(missing) + ". Please use the template.")

    notes = []
    if "Epic" not in raw:
        raw["Epic"] = [f"Row {i}" for i in range(2, len(raw) + 2)]
    if "Target Date" not in raw:
        raw["Target Date"] = pd.NaT
        notes.append("There is no Target Date column, so only the prediction is checked.")
    for column in ("Activation Date", "Target Date"):
        raw[column] = to_dates(raw[column])

    def drop(bad, text):
        nonlocal raw
        if bad.any():
            notes.append(f"{int(bad.sum())} row(s) skipped: {text}.")
            raw = raw[~bad]

    drop(raw["Activation Date"].isna(), "no valid activation date")
    drop(raw["Target Date"] < raw["Activation Date"], "the target date is before the activation date")
    if "Owner Epic Count" not in raw:
        raw = raw.assign(**{"Owner Epic Count": raw.groupby("Owner")["Owner"].transform("size")})
    raw = raw.assign(**{"Owner Epic Count": pd.to_numeric(raw["Owner Epic Count"], errors="coerce")})
    drop(~(raw["Owner Epic Count"] >= 1), "no valid owner epic count")
    for column in CATEGORIES:
        new = sorted(set(raw[column].astype(str)) - set(known[column]))
        if new:
            notes.append(f"The model has not seen this {column.lower()}: {', '.join(new)}. The prediction ignores it.")
    if raw.empty:
        raise FileProblem(" ".join(["No Epic in this file can be scored.", *notes]))
    return add_dates(raw.assign(**{c: raw[c].astype(str) for c in CATEGORIES})), notes
