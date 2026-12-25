from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().with_name("model.pkl")


@st.cache_resource
def load_model():
	return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Food Delivery Time", page_icon="🍽️", layout="centered")
st.title("Food delivery time estimator")
st.write("Enter the order and delivery details to estimate the delivery time.")

try:
	model = load_model()
except (FileNotFoundError, ModuleNotFoundError, ValueError) as error:
	st.error(f"Could not load the prediction model: {error}")
	st.stop()

with st.form("delivery_prediction"):
	st.subheader("Order details")
	order_left, order_right = st.columns(2)
	with order_left:
		distance = st.number_input(
			"Distance (km)", min_value=0.1, max_value=30.0, value=4.0, step=0.1
		)
		items_count = st.number_input(
			"Number of items", min_value=1, max_value=20, value=2, step=1
		)
		order_value = st.number_input(
			"Order value (Rs.)", min_value=1.0, max_value=10000.0, value=450.0, step=50.0
		)
	with order_right:
		restaurant_type = st.selectbox(
			"Restaurant type",
			["biryani", "cafe", "chinese", "fast food", "north indian", "south indian"],
			format_func=str.title,
		)
		zone = st.selectbox(
			"Delivery zone",
			["central", "east", "north", "south", "west"],
			format_func=str.title,
		)

	st.subheader("Delivery conditions")
	delivery_left, delivery_middle, delivery_right = st.columns(3)
	with delivery_left:
		weather = st.selectbox(
			"Weather", ["clear", "cloudy", "foggy", "rainy", "stormy"], format_func=str.title
		)
	with delivery_middle:
		traffic = st.selectbox(
			"Traffic", ["low", "medium", "high", "jam"], format_func=str.title
		)
	with delivery_right:
		vehicle_type = st.selectbox(
			"Vehicle", ["bicycle", "bike", "electric scooter", "scooter"], format_func=str.title
		)

	rider_left, rider_middle, rider_right = st.columns(3)
	with rider_left:
		rider_experience = st.number_input(
			"Rider experience (years)", min_value=0.0, max_value=30.0, value=2.0, step=0.5
		)
	with rider_middle:
		rider_rating = st.number_input(
			"Rider rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1
		)
	with rider_right:
		prep_time = st.number_input(
			"Preparation time (minutes)", min_value=1, max_value=120, value=18, step=1
		)

	submitted = st.form_submit_button("Estimate delivery time", type="primary", use_container_width=True)

if submitted:
	order = pd.DataFrame(
		[
			{
				"Distance (km)": distance,
				"items_count": items_count,
				"Order Value": order_value,
				"Weather": weather,
				"traffic": traffic,
				"Vehicle Type": vehicle_type,
				"rider_experience_yrs": rider_experience,
				"Rider Rating": rider_rating,
				"prep_time_min": prep_time,
				"Zone ": zone,
				"restaurant_type": restaurant_type,
			}
		]
	)
	features = pd.get_dummies(order).reindex(columns=model.feature_names_in_, fill_value=0)
	estimate = max(0, float(model.predict(features)[0]))
	st.success(f"Estimated delivery time: **{estimate:.0f} minutes**")
	st.caption("This is an estimate based on the saved model and the details provided.")
