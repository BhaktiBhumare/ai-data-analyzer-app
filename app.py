import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score
from sklearn.preprocessing import LabelEncoder

st.title("AI Data Analyzer App")

file = st.file_uploader("Upload your CSV file")

if file:
    df = pd.read_csv(file, encoding='latin1')

    st.subheader("Dataset Preview")
    st.dataframe(df)

    # Remove Id if exists
    if "Id" in df.columns:
        df = df.drop("Id", axis=1)

    st.subheader("Summary Statistics")
    st.write(df.describe(include='all'))

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    st.subheader("Data Visualization")

    numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns

    if len(numeric_columns) > 0:
        column = st.selectbox("Select column to visualize", numeric_columns)
        fig, ax = plt.subplots()
        sns.histplot(df[column], kde=True, ax=ax)
        st.pyplot(fig)

    st.subheader("AI Prediction Model")

    columns = df.columns.tolist()

    x_cols = st.multiselect("Select Independent Variables (X)", columns)
    y_col = st.selectbox("Select Dependent Variable (Y)", columns)

    if x_cols and y_col:

        if y_col not in x_cols:

            if st.button("Train Model"):

                data = df[x_cols + [y_col]].dropna()

                X = data[x_cols]
                y = data[y_col]

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )

                # 🔹 If Y is numeric → Regression
                if y.dtype in ['int64', 'float64']:

                    model = LinearRegression()
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)

                    score = r2_score(y_test, predictions)

                    st.success("Regression Model Trained Successfully")
                    st.write("R2 Score:", score)

                # 🔹 If Y is categorical → Classification
                else:

                    le = LabelEncoder()
                    y_train = le.fit_transform(y_train)
                    y_test = le.transform(y_test)

                    model = LogisticRegression(max_iter=200)
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)

                    score = accuracy_score(y_test, predictions)

                    st.success("Classification Model Trained Successfully")
                    st.write("Accuracy:", score)

        else:
            st.error("X and Y must be different")