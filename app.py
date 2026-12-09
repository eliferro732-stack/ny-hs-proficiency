import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import streamlit as st

st.set_page_config(page_title="NY High School Proficiency", layout="wide")

# ---- load the data and the model from the notebook ----
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    df = pd.read_csv("ny_highschools_2025_merged.csv")
    df = df[df["model_ready"] == 1].copy()
    not_tested = ["not_tested_ela", "not_tested_math", "not_tested_science", "not_tested_global_hist", "not_tested_us_hist"]
    df = df[df[not_tested].mean(axis=1) < 50].copy()
    df["spend_change_pct"] = df["spend_change_pct"].fillna(0)
    df["spend_vs_district_pct"] = df["spend_vs_district_pct"].fillna(0)
    df["district_spend_pp"] = df["district_spend_pp"].fillna(df["spend_pp_total"])

    nyc_dist = df["district_name"].str.startswith("NYC GEOG")
    df["area"] = np.where(nyc_dist, "NYC " + df["district_name"].str.replace("NYC GEOG DIST ", ""),
                          df["county"].str.title() + " County")
    df.loc[(df["nyc"] == 1) & ~nyc_dist, "area"] = "NYC charters - " + df["county"].str.title()
    df["label"] = df["school_name"] + " (" + df["area"] + ")"
    return df

def predict(rows):
    X = pd.concat([rows[m["features"]], pd.get_dummies(rows["nrc_category"], prefix="nrc", dtype=float)], axis=1)
    X = X.reindex(columns=m["columns"], fill_value=0)
    return m["net"].predict(np.clip(m["scaler"].transform(X.values), -5, 5)) * 100

m = load_model()
df = load_data()
df["pred"] = predict(df)
df["gap"] = df["prof_avg"] - df["pred"]

st.title("NY High School Proficiency Predictor")
st.write("Predicts a school's average Regents proficiency (prof_avg) from its funding and student population, "
         "to show which areas and schools need the most support.")
st.caption("The model finds patterns in 2025 NYSED data, not causes. Higher spending goes with slightly lower scores "
           "here because high-need schools receive more money.")

tab1, tab2, tab3 = st.tabs(["Areas", "Schools", "What if"])

# ---- tab 1: rank every area ----
with tab1:
    region = st.radio("Region", ["All of NY", "NYC only", "Outside NYC"], horizontal=True)
    sort = st.radio("Sort by", ["Lowest predicted", "Lowest actual", "Furthest below prediction"], horizontal=True)
    sub = df
    if region == "NYC only":
        sub = df[df["nyc"] == 1]
    elif region == "Outside NYC":
        sub = df[df["nyc"] == 0]

    areas = sub.groupby("area").agg(schools=("prof_avg", "size"), actual=("prof_avg", "mean"),
                                    predicted=("pred", "mean"), gap=("gap", "mean"),
                                    econ=("pct_econ_disadv", "mean"), ell=("pct_ell", "mean"),
                                    swd=("pct_swd", "mean"), spend=("spend_pp_total", "mean")).round(1)
    areas.columns = ["Schools", "Actual", "Predicted", "Gap", "% econ disadvantaged", "% ELL", "% SWD",
                     "Spending per pupil"]
    sort_col = {"Lowest predicted": "Predicted", "Lowest actual": "Actual", "Furthest below prediction": "Gap"}
    titles = {"Lowest predicted": "with the lowest predicted proficiency",
              "Lowest actual": "with the lowest actual proficiency",
              "Furthest below prediction": "furthest below their prediction"}
    areas = areas[areas["Schools"] >= 3].sort_values(sort_col[sort])

    n = st.slider("Areas to show", 5, len(areas), 15)
    low = areas.head(n)
    pos = np.arange(len(low))

    fig, ax = plt.subplots(figsize=(9, 0.35 * n + 1.5))
    ax.barh(pos - 0.2, low["Actual"], 0.4, label="actual")
    ax.barh(pos + 0.2, low["Predicted"], 0.4, label="predicted")
    ax.set_yticks(pos)
    ax.set_yticklabels(low.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("average prof_avg")
    ax.set_title(f"{n} areas {titles[sort]}")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    st.write(f"All {len(areas)} areas in the same order (areas with at least 3 schools). "
             "Gap = actual minus predicted.")
    st.dataframe(areas)

# ---- tab 2: look up one area and its schools ----
with tab2:
    area = st.selectbox("Area", sorted(df["area"].unique()))
    sub = df[df["area"] == area].sort_values("gap")

    c1, c2, c3 = st.columns(3)
    c1.metric("Schools", len(sub))
    c2.metric("Average actual", f"{sub['prof_avg'].mean():.1f}")
    c3.metric("Average predicted", f"{sub['pred'].mean():.1f}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(df["prof_avg"], df["pred"], s=8, alpha=0.2, color="gray", label="all schools")
    ax.scatter(sub["prof_avg"], sub["pred"], s=30, color="red", label=area)
    ax.plot([0, 100], [0, 100], "k--", lw=1, label="perfect prediction")
    ax.set_xlabel("actual prof_avg")
    ax.set_ylabel("predicted prof_avg")
    ax.legend()
    ax.grid(alpha=0.3)
    left, right = st.columns(2)
    left.pyplot(fig)
    plt.close(fig)

    st.write("Schools in this area. A negative gap means the school scores below what the model expects for "
             "its students and funding.")
    table = sub[["school_name", "prof_avg", "pred", "gap", "spend_pp_total", "pct_econ_disadv", "pct_ell", "pct_swd"]].round(1)
    table.columns = ["School", "Actual", "Predicted", "Gap", "Spending per pupil", "% econ disadvantaged", "% ELL",
                     "% SWD"]
    st.dataframe(table, hide_index=True)

# ---- tab 3: change a school's numbers and predict again ----
with tab3:
    name = st.selectbox("School", sorted(df["label"]))
    st.caption("Sliders cover spending (the project's focus) and three of the strongest predictors: % economically "
               "disadvantaged, % English language learners and % students with disabilities. The other 23 features "
               "stay at the school's real values.")
    school = df[df["label"] == name].copy()

    c1, c2 = st.columns(2)
    spend = c1.slider("Spending per pupil ($)", 10000, 60000, int(school["spend_pp_total"].iloc[0]), 500)
    econ = c1.slider("% economically disadvantaged", 0.0, 100.0, float(school["pct_econ_disadv"].iloc[0]), 0.5)
    ell = c2.slider("% English language learners", 0.0, 100.0, float(school["pct_ell"].iloc[0]), 0.5)
    swd = c2.slider("% students with disabilities", 0.0, 100.0, float(school["pct_swd"].iloc[0]), 0.5)

    new = school.copy()
    new["spend_pp_total"] = spend
    new["pct_econ_disadv"] = econ
    new["pct_ell"] = ell
    new["pct_swd"] = swd
    old_pred = school["pred"].iloc[0]
    new_pred = predict(new)[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Actual prof_avg", f"{school['prof_avg'].iloc[0]:.1f}")
    c2.metric("Predicted now", f"{old_pred:.1f}")
    c3.metric("Predicted with your changes", f"{new_pred:.1f}", f"{new_pred - old_pred:+.1f}")
