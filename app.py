import pandas as pd
import streamlit as st
from model import add_features, load_data, train
from plots import all_plots, confusion_plot

st.set_page_config(page_title="Titanic Survival Prediction", layout="wide")


@st.cache_resource
def setup():
    df = load_data()
    return (df, *train(df))


df, model, metrics, cm, scores = setup()
st.title("Titanic survival prediction")
data_tab, eda_tab, perf_tab, pred_tab = st.tabs(["Dataset", "EDA", "Model performance", "Predict"])

with data_tab:
    a, b, c = st.columns(3)
    a.metric("Passengers", len(df))
    b.metric("Columns", df.shape[1])
    c.metric("Survival rate", f"{df.Survived.mean():.1%}")
    st.dataframe(df.head(20))
    st.subheader("Statistical summary")
    st.dataframe(df.describe())
    st.subheader("Data types and missing values")
    st.dataframe(pd.DataFrame({"Type": df.dtypes.astype(str), "Missing": df.isnull().sum()}))

with eda_tab:
    notes = {
        "age": "Most passengers were young adults, roughly 20 to 40 years old.",
        "fare": "Fares are strongly right-skewed: most were cheap, a few very expensive.",
        "gender": "Women survived at a far higher rate than men.",
        "class": "Survival falls from first class to third class.",
        "corr": "Higher class (lower Pclass number) and higher fare go with survival.",
    }
    cols = st.columns(2)
    for i, (name, fig) in enumerate(all_plots(df).items()):
        cols[i % 2].pyplot(fig)
        cols[i % 2].caption(notes[name])

with perf_tab:
    for col, (name, value) in zip(st.columns(4), metrics.items()):
        col.metric(name, f"{value:.1%}")
    left, right = st.columns(2)
    left.pyplot(confusion_plot(cm))
    right.dataframe(scores, hide_index=True)

with pred_tab:
    pclass = st.selectbox("Passenger class", [1, 2, 3], index=2)
    sex = st.selectbox("Gender", ["female", "male"])
    age = st.slider("Age", 1, 80, 28)
    sibsp = st.number_input("Siblings or spouses aboard", 0, 8, 0)
    parch = st.number_input("Parents or children aboard", 0, 6, 0)
    fare = st.number_input("Fare", 0.0, 520.0, 14.5)
    port = st.selectbox("Port of embarkation", ["S", "C", "Q"],
                        format_func={"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}.get)
    if st.button("Predict survival"):
        row = pd.DataFrame([{"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
                             "Parch": parch, "Fare": fare, "Embarked": port}])
        p = model.predict_proba(add_features(row))[0, 1]
        (st.success if p >= 0.5 else st.error)(
            f"{'Likely to survive' if p >= 0.5 else 'Unlikely to survive'} (survival probability {p:.0%})")
