import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.express as px

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================================================
# Page Config
# ==========================================================

st.set_page_config(
    page_title="Twitter Airline Sentiment Analysis",
    page_icon="✈️",
    layout="wide"
)


# ==========================================================
# Load Artifacts
# ==========================================================

@st.cache_resource
def load_artifacts():

    model = load_model(
        "models/lstm_sentiment_model.keras"
    )

    with open(
        "models/tokenizer.pkl",
        "rb"
    ) as f:
        tokenizer = pickle.load(f)

    with open(
        "models/label_encoder.pkl",
        "rb"
    ) as f:
        label_encoder = pickle.load(f)

    return model, tokenizer, label_encoder


model, tokenizer, label_encoder = load_artifacts()


# ==========================================================
# Constants
# ==========================================================

MAX_LEN = 50


# ==========================================================
# Prediction Function
# ==========================================================

def predict_sentiment(text):

    seq = tokenizer.texts_to_sequences([text])

    padded = pad_sequences(
        seq,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )[0]

    predicted_class = np.argmax(prediction)

    sentiment = label_encoder.inverse_transform(
        [predicted_class]
    )[0]

    confidence = prediction[predicted_class]

    return sentiment, confidence, prediction


# ==========================================================
# Header
# ==========================================================

st.title("✈️ Twitter Airline Sentiment Analysis Dashboard")

st.markdown(
    """
Analyze airline-related tweets using a Deep Learning **LSTM Sentiment Analysis Model**.

The model classifies tweets into:

- 😊 Positive
- 😐 Neutral
- 😠 Negative
"""
)

# ==========================================================
# Input
# ==========================================================

tweet = st.text_area(
    "Enter Tweet",
    height=150,
    placeholder="Type a tweet here..."
)

# ==========================================================
# Prediction
# ==========================================================

if st.button("Predict Sentiment"):

    if tweet.strip() == "":
        st.warning(
            "Please enter a tweet."
        )

    else:

        sentiment, confidence, probs = predict_sentiment(tweet)

        classes = list(
            label_encoder.classes_
        )

        # ==================================================
        # Prediction Card
        # ==================================================

        st.markdown("---")

        st.subheader("Prediction Result")
        # ==================================================
        # Confidence Level
        # ==================================================

        if confidence >= 0.85:
            confidence_level = "🟢 High Confidence"

        elif confidence >= 0.60:
            confidence_level = "🟡 Moderate Confidence"

        else:
            confidence_level = "🔴 Low Confidence"

        if sentiment == "positive":

            st.success(
                f"😊 POSITIVE\n\nConfidence: {confidence:.2%}"
            )

            st.balloons()

        elif sentiment == "negative":

            st.error(
                f"😠 NEGATIVE\n\nConfidence: {confidence:.2%}"
            )

        else:

            st.info(
                f"😐 NEUTRAL\n\nConfidence: {confidence:.2%}"
            )
            # ==================================================
            # Model Confidence
            # ==================================================

            st.subheader("Model Confidence")

            if confidence >= 0.90:
                st.success("🟢 High Confidence")

            elif confidence >= 0.70:
                st.warning("🟡 Moderate Confidence")

            else:
                st.error("🔴 Low Confidence")

        # ==================================================
        # Sentiment Strength
        # ==================================================

        max_score = max(probs)

        if max_score >= 0.90:
            strength = "🔥 Very Strong"

        elif max_score >= 0.70:
            strength = "⚡ Strong"

        else:
            strength = "💡 Mild"

        st.subheader("Sentiment Strength")

        st.info(strength)

        # ==================================================
        # Metrics Dashboard
        # ==================================================

        st.subheader("Sentiment Metrics")

        positive_score = probs[
            classes.index("positive")
        ] * 100

        neutral_score = probs[
            classes.index("neutral")
        ] * 100

        negative_score = probs[
            classes.index("negative")
        ] * 100

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "😊 Positive",
            f"{positive_score:.1f}%"
        )

        col2.metric(
            "😐 Neutral",
            f"{neutral_score:.1f}%"
        )

        col3.metric(
            "😠 Negative",
            f"{negative_score:.1f}%"
        )

        # ==================================================
        # DataFrame
        # ==================================================

        results_df = pd.DataFrame({

            "Sentiment": classes,

            "Probability": probs * 100

        })

        # ==================================================
        # Charts
        # ==================================================

        st.subheader(
            "Probability Distribution"
        )

        col1, col2 = st.columns(2)

        with col1:

            fig_bar = px.bar(
                results_df,
                x="Sentiment",
                y="Probability",
                text="Probability",
                title="Sentiment Probability"
            )

            fig_bar.update_traces(
                texttemplate="%{y:.1f}%",
                textposition="outside"
            )

            st.plotly_chart(
                fig_bar,
                use_container_width=True
            )

        with col2:

            fig_pie = px.pie(
                results_df,
                names="Sentiment",
                values="Probability",
                title="Sentiment Distribution"
            )

            st.plotly_chart(
                fig_pie,
                use_container_width=True
            )

        # ==================================================
        # Detailed Scores
        # ==================================================

        st.subheader("Detailed Scores")

        for sentiment_name, score in zip(
            classes,
            probs
        ):

            st.write(
                f"**{sentiment_name.capitalize()}** : {score:.2%}"
            )

            st.progress(
                float(score)
            )

# ==========================================================
# Sample Tweets
# ==========================================================

st.markdown("---")

st.subheader("Try Sample Tweets")

st.code(
"""
Positive:
I had a wonderful flight. The crew was amazing.

Neutral:
My flight departs from New York at 6 PM.

Negative:
My flight was delayed for 5 hours and the service was terrible.
"""
)

st.markdown("---")

st.caption(
    "Built using TensorFlow, LSTM, Streamlit, Plotly, and the Twitter Airline Sentiment Dataset."
)