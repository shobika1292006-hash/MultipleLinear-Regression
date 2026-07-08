import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.title("Multiple Linear Regression App")

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    # Read CSV
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset")
    st.write(df.head())

    st.subheader("Columns")
    st.write(list(df.columns))

    # Select X columns
    x_columns = st.multiselect(
        "Select 2 Independent Variables (X)",
        df.columns
    )

    # Select Y column
    y_column = st.selectbox(
        "Select Dependent Variable (Y)",
        df.columns
    )

    if len(x_columns) == 2:

        X = df[x_columns]
        Y = df[y_column]

        # Train model
        model = LinearRegression()
        model.fit(X, Y)

        # Prediction
        y_pred = model.predict(X)

        st.subheader("Model Details")

        st.write("Intercept:")
        st.write(model.intercept_)

        st.write("Coefficients:")
        st.write(model.coef_)

        st.write("R² Score:")
        st.write(r2_score(Y, y_pred))

        st.subheader("Predict New Value")

        x1 = st.number_input(
            f"Enter {x_columns[0]}",
            value=0.0
        )

        x2 = st.number_input(
            f"Enter {x_columns[1]}",
            value=0.0
        )

        if st.button("Predict"):

            prediction = model.predict(
                [[x1, x2]]
            )

            st.success(
                f"Predicted {y_column}: {prediction[0]:.2f}"
            )

    else:
        st.warning(
            "Please select exactly 2 independent variables."
        )