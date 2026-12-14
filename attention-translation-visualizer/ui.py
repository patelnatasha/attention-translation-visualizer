import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="Neural Translation Attention Visualizer", page_icon="🧠", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.title("🧠 Machine Translation Attention Visualizer")
st.caption("Explore how a GRU encoder-decoder with Bahdanau attention aligns English input tokens with generated French output tokens.")

with st.sidebar:
    st.header("Model information")
    st.write("**Architecture:** Bidirectional GRU encoder + GRU decoder")
    st.write("**Attention:** Bahdanau additive attention")
    st.write("**Attention layers:** 1")
    st.write("**Translation direction:** English → French")
    st.divider()
    st.write("API endpoint")
    st.code(API_URL)

source_text = st.text_area(
    "Enter an English sentence",
    value="The weather is beautiful today.",
    height=110,
    placeholder="Type an English sentence...",
)

if st.button("Translate and visualize attention", type="primary"):
    if not source_text.strip():
        st.warning("Please enter a sentence first.")
    else:
        try:
            with st.spinner("Generating translation and attention weights..."):
                response = requests.post(
                    f"{API_URL}/translate",
                    json={"text": source_text, "max_output_length": 40},
                    timeout=180,
                )
                response.raise_for_status()
                result = response.json()

            st.subheader("French translation")
            st.success(result["translation"] or "(The model did not generate a token.)")
            st.caption(f"Attention mechanism: {result['attention_layer']}")

            src_tokens = result["source_tokens"]
            tgt_tokens = result["target_tokens"]
            weights = result["attention"]

            if tgt_tokens and weights:
                frame = pd.DataFrame(weights, index=tgt_tokens, columns=src_tokens)
                fig = px.imshow(
                    frame,
                    labels={"x": "English source token", "y": "French generated token", "color": "Attention weight"},
                    x=src_tokens,
                    y=tgt_tokens,
                    color_continuous_scale="Viridis",
                    aspect="auto",
                    text_auto=".2f",
                )
                fig.update_layout(
                    title="Token-level attention heatmap",
                    xaxis_side="bottom",
                    height=max(380, 45 * len(tgt_tokens) + 150),
                    margin=dict(l=100, r=30, t=70, b=100),
                )
                fig.update_xaxes(tickangle=-35)
                st.plotly_chart(fig, use_container_width=True)
                st.info("Each row is a generated French token. Each column is an English source token. Larger weights show where the decoder placed more attention for that output step.")
                with st.expander("View raw attention weights"):
                    st.dataframe(frame.style.format("{:.4f}"), use_container_width=True)
            else:
                st.warning("No attention matrix was returned. Try a different sentence.")
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to the API. Start it with: uvicorn src.api:app --host 127.0.0.1 --port 8000")
        except requests.exceptions.RequestException as exc:
            st.error(f"API request failed: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")

st.divider()
st.markdown(
    "**How to read this chart:** follow a target-token row across the source words. "
    "A concentrated row indicates the decoder focused strongly on a few source positions; "
    "a diffuse row indicates attention was distributed across several positions."
)
