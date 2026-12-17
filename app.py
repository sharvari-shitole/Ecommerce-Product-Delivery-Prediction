"""
Streamlit application for e-commerce delivery prediction.

Run from the project folder with:
    python -m streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    PROJECT_DIR
    / "Models"
    / "final_delivery_prediction_model.joblib"
)

st.set_page_config(
    page_title="E-Commerce Delivery Prediction",
    page_icon="📦",
    layout="wide",
)


@st.cache_resource
def load_model(model_path, model_mtime):
    """Load the saved preprocessing and classification pipeline."""
    return joblib.load(model_path)


def build_input_dataframe(
    warehouse_block,
    mode_of_shipment,
    customer_care_calls,
    customer_rating,
    product_cost,
    prior_purchases,
    product_importance,
    gender,
    discount_offered,
    weight_in_grams,
):
    """Create a one-row DataFrame using the notebook's feature names."""
    input_data = {
        "Warehouse_block": [warehouse_block],
        "Mode_of_Shipment": [mode_of_shipment],
        "Customer_care_calls": [customer_care_calls],
        "Customer_rating": [customer_rating],
        "Cost_of_the_Product": [product_cost],
        "Prior_purchases": [prior_purchases],
        "Product_importance": [product_importance],
        "Gender": [gender],
        "Discount_offered": [discount_offered],
        "Weight_in_gms": [weight_in_grams],
    }

    return pd.DataFrame(input_data)


def main():
    """Render the delivery prediction interface."""
    st.title("📦 E-Commerce Product Delivery Prediction")
    st.write(
        "Enter the shipment and product details below to estimate "
        "whether the delivery is likely to be on time or delayed."
    )

    st.caption(
        "Prediction is generated using the tuned Decision Tree "
        "pipeline trained in the capstone notebook."
    )

    if not MODEL_PATH.exists():
        st.error(
            "The trained model file was not found. Expected location: "
            f"`{MODEL_PATH}`"
        )
        st.info(
            "Make sure the Models folder and "
            "final_delivery_prediction_model.joblib are present "
            "inside your E-commerce project folder."
        )
        st.stop()

    try:
       model = load_model(
    str(MODEL_PATH),
    MODEL_PATH.stat().st_mtime_ns,
)
    except Exception as error:
        st.error(f"Unable to load the trained model: {error}")
        st.stop()

    st.divider()
    st.subheader("Shipment details")

    with st.form("delivery_prediction_form"):
        first_column, second_column = st.columns(2)

        with first_column:
            warehouse_block = st.selectbox(
                "Warehouse block",
                options=["A", "B", "C", "D", "F"],
            )

            mode_of_shipment = st.selectbox(
                "Mode of shipment",
                options=["Flight", "Road", "Ship"],
            )

            customer_care_calls = st.number_input(
                "Customer care calls",
                min_value=2,
                max_value=7,
                value=4,
                step=1,
            )

            customer_rating = st.slider(
                "Customer rating",
                min_value=1,
                max_value=5,
                value=3,
            )

            product_cost = st.number_input(
                "Cost of the product",
                min_value=96,
                max_value=310,
                value=200,
                step=1,
            )

        with second_column:
            prior_purchases = st.number_input(
                "Prior purchases",
                min_value=2,
                max_value=10,
                value=3,
                step=1,
            )

            product_importance = st.selectbox(
                "Product importance",
                options=["low", "medium", "high"],
            )

            gender = st.selectbox(
                "Gender",
                options=["F", "M"],
                format_func=lambda value: (
                    "Female" if value == "F" else "Male"
                ),
            )

            discount_offered = st.number_input(
                "Discount offered",
                min_value=1,
                max_value=65,
                value=5,
                step=1,
            )

            weight_in_grams = st.number_input(
                "Weight (in grams)",
                min_value=1001,
                max_value=7846,
                value=3000,
                step=1,
            )

        submitted = st.form_submit_button(
            "Predict delivery status",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_df = build_input_dataframe(
            warehouse_block=warehouse_block,
            mode_of_shipment=mode_of_shipment,
            customer_care_calls=int(customer_care_calls),
            customer_rating=int(customer_rating),
            product_cost=int(product_cost),
            prior_purchases=int(prior_purchases),
            product_importance=product_importance,
            gender=gender,
            discount_offered=int(discount_offered),
            weight_in_grams=int(weight_in_grams),
        )

        try:
            prediction = int(model.predict(input_df)[0])

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                model_classes = list(model.classes_)

                delayed_probability = float(
                    probabilities[model_classes.index(1)]
                )
                on_time_probability = float(
                    probabilities[model_classes.index(0)]
                )
            else:
                delayed_probability = None
                on_time_probability = None

        except Exception as error:
            st.error(f"Prediction could not be generated: {error}")
            st.stop()

        st.divider()
        st.subheader("Prediction result")

        if prediction == 1:
            st.error("Predicted delivery status: DELAYED")
        else:
            st.success("Predicted delivery status: ON TIME")

        if delayed_probability is not None:
            result_column_1, result_column_2 = st.columns(2)

            with result_column_1:
                st.metric(
                    "Probability of delay",
                    f"{delayed_probability:.1%}",
                )

            with result_column_2:
                st.metric(
                    "Probability of on-time delivery",
                    f"{on_time_probability:.1%}",
                )

            st.caption(
                "These probabilities are model estimates, not "
                "guarantees of the actual delivery outcome."
            )

        with st.expander("Review submitted shipment details"):
            st.dataframe(
                input_df,
                use_container_width=True,
                hide_index=True,
            )

    st.divider()
    st.caption(
        "Capstone project | E-Commerce Product Delivery Prediction"
    )


if __name__ == "__main__":
    main()
