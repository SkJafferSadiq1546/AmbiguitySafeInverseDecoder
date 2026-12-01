import os
import sys
import io
import hashlib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from train import train_for_column

st.set_page_config(page_title="Ambiguity-Safe Inverse Decoder", page_icon="🔄", layout="wide")
st.title("🔄 Ambiguity-Safe Inverse Decoder")
st.markdown("""**A generalized framework for one-hot encoded categorical data.**

Select a categorical column from the sample dataset or upload your own CSV. The system learns its category vocabulary, generates one-hot vectors, simulates noisy inputs and decides whether inverse decoding is SAFE, AMBIGUOUS or INVALID.""")
st.divider()

@st.cache_data
def load_sample():
    return pd.read_csv(os.path.join(ROOT, "data", "categories.csv"))

@st.cache_resource
def cached_training(csv_bytes, column):
    frame = pd.read_csv(io.BytesIO(csv_bytes))
    return train_for_column(frame, column, samples_per_category=250)

source = st.radio("Choose dataset", ["Built-in multi-domain dataset", "Upload your own CSV"], horizontal=True)
if source == "Built-in multi-domain dataset":
    df = load_sample()
    st.caption("Built-in sample dataset includes 12 domains such as colors, animals, fruits, vehicles, countries, departments, products, education, sports, programming languages, food and weather.")
else:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV to continue. Your file should contain at least one column with two or more distinct category values.")
        st.stop()
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}"); st.stop()
if df.empty or len(df.columns) == 0:
    st.error("The dataset is empty or has no columns."); st.stop()
valid_columns = [c for c in df.columns if df[c].dropna().astype(str).str.strip().nunique() >= 2]
if not valid_columns:
    st.error("No categorical column with at least two distinct non-empty values was found."); st.stop()
column = st.selectbox("Select the categorical column to encode", valid_columns)
values = df[column].dropna().astype(str).str.strip()
values = values[values != ""]
categories = values.drop_duplicates().tolist()
st.write(f"**Selected column:** {column}  |  **Unique categories:** {len(categories)}  |  **Rows with values:** {len(values)}")
with st.expander("Preview dataset and category vocabulary"):
    st.dataframe(df.head(10), use_container_width=True)
    st.write(categories)

csv_bytes = df.to_csv(index=False).encode("utf-8")
dataset_signature = hashlib.sha256(csv_bytes + column.encode("utf-8")).hexdigest()
if st.session_state.get("dataset_signature") != dataset_signature:
    for state_key in ["encoded_vector", "original_category", "noisy_vector", "result"]:
        st.session_state.pop(state_key, None)
    st.session_state["dataset_signature"] = dataset_signature

with st.spinner("Training a decoder for the selected category column..."):
    try:
        encoder, decoder, metrics = cached_training(csv_bytes, column)
    except Exception as exc:
        st.error(f"Training failed: {exc}"); st.stop()

st.success("Decoder trained for the selected category column.")
a, b, c, d = st.columns(4)
a.metric("Categories", metrics["categories"]); b.metric("One-hot features", metrics["features"]); c.metric("Generated samples", metrics["samples"]); d.metric("Holdout accuracy", f"{metrics['accuracy']*100:.2f}%")
st.caption("Accuracy is measured on a held-out portion of synthetically generated noisy vectors. It is not a measure of performance on real-world noisy data.")
with st.expander("View model evaluation report"):
    st.code(metrics["report"])

st.sidebar.header("⚙️ Decoder settings")
confidence = st.sidebar.slider("Minimum confidence", 0.50, 0.99, 0.60, 0.01)
margin = st.sidebar.slider("Minimum top-two probability difference", 0.01, 0.50, 0.10, 0.01)
noise_level = st.sidebar.slider("Noise level", 0.00, 0.50, 0.15, 0.01)

st.header("1. Select an original category")
category = st.selectbox("Choose a value", categories)
if st.button("Generate one-hot vector", type="primary", use_container_width=True):
    st.session_state["original_category"] = category
    st.session_state["encoded_vector"] = encoder.transform([[category]])[0]
    st.session_state.pop("noisy_vector", None); st.session_state.pop("result", None)
if "encoded_vector" in st.session_state:
    st.header("2. One-hot representation")
    st.write(f"Original category: **{st.session_state.get('original_category', category)}**")
    st.code(str(st.session_state["encoded_vector"].astype(int).tolist()))
    st.caption("Each category receives a unique vector position. The vector length changes automatically with the number of unique categories.")

    st.header("3. Simulate noise or enter a test vector")
    if st.button("Generate noisy vector", use_container_width=True):
        base = st.session_state["encoded_vector"]
        st.session_state["noisy_vector"] = np.clip(base + np.random.normal(0, noise_level, len(base)), 0, 1)
        st.session_state.pop("result", None)
    if "noisy_vector" in st.session_state:
        st.write("Generated noisy vector:")
        st.code(str(np.round(st.session_state["noisy_vector"], 4).tolist()))
    default_vector = ", ".join(str(round(float(x), 4)) for x in st.session_state.get("noisy_vector", st.session_state["encoded_vector"]))
    vector_text = st.text_input("Optional: edit/paste a comma-separated vector", value=default_vector, help="Use values from 0 to 1. Vector length must equal the number of categories.")
    if st.button("Perform ambiguity-safe inverse decoding", type="primary", use_container_width=True):
        try:
            vector = np.array([float(x.strip()) for x in vector_text.split(",") if x.strip() != ""], dtype=float)
            st.session_state["result"] = decoder.safe_decode(vector, margin, confidence)
        except ValueError:
            st.session_state["result"] = {"status":"INVALID", "prediction":None, "confidence":0.0, "difference":0.0, "message":"Enter a comma-separated list of numeric values."}

if "result" in st.session_state:
    result = st.session_state["result"]
    st.header("4. Inverse decoding result")
    if result["status"] == "SAFE": st.success("✅ SAFE — a category can be returned with the configured criteria.")
    elif result["status"] == "AMBIGUOUS": st.warning("⚠️ AMBIGUOUS — the decoder abstains instead of forcing a category.")
    else: st.error("❌ INVALID — the input does not satisfy the vector requirements.")
    x, y, z = st.columns(3)
    x.metric("Decoded category", result.get("prediction") or "No decision")
    y.metric("Top confidence", f"{result.get('confidence',0)*100:.2f}%")
    z.metric("Top-two difference", f"{result.get('difference',0)*100:.2f}%")
    st.write(result["message"])
    if result.get("top_candidate"):
        st.write(f"Top candidate: **{result['top_candidate']}**  |  Second candidate: **{result['second_best']}** ({result['second_confidence']*100:.2f}%)")
    if len(result.get("classes", [])):
        probability_df = pd.DataFrame({"Category": result["classes"], "Probability": result["probabilities"]})
        probability_df["Probability (%)"] = (probability_df["Probability"]*100).round(2)
        st.subheader("Candidate probability analysis")
        st.dataframe(probability_df[["Category", "Probability (%)"]].sort_values("Probability (%)", ascending=False), use_container_width=True)

st.divider()
st.subheader("5. Structural validation examples")
st.markdown("""- **SAFE:** a valid one-hot vector or a noisy vector that passes confidence and margin checks.
- **AMBIGUOUS:** a valid numeric vector for which the model is not confident enough, or the top candidates are too close.
- **INVALID:** wrong vector length, values outside [0, 1], NaN/infinity, all-zero vector, or a strict binary multi-hot vector.""")
st.caption("Ambiguity-Safe Inverse Decoding for One-Hot Encoded Categories | Dynamic categorical vocabulary")
