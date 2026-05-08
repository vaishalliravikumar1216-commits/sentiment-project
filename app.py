import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords

# ----------------------------------------------------------
# INITIAL SETUP
# ----------------------------------------------------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

st.set_page_config(page_title="Universal Sentiment Analyzer", layout="wide")

# Load trained model & vectorizer
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ----------------------------------------------------------
# HEADER
# ----------------------------------------------------------



# ----------------------------------------------------------
# TEXT CLEANING FUNCTION
# ----------------------------------------------------------
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

# ----------------------------------------------------------
# MANUAL TEXT ANALYSIS SECTION
# ----------------------------------------------------------
st.header("🧠 Real-Time Text Sentiment Analysis")

user_input = st.text_area("Enter your text:", placeholder="e.g., I absolutely loved the new update!")

if st.button("🚀 Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter text first.")
    else:
        with st.spinner("Analyzing and visualizing sentiment..."):
            cleaned_text = clean_text(user_input)
            vector = vectorizer.transform([cleaned_text])
            prediction = model.predict(vector)[0]
            probabilities = model.predict_proba(vector)[0]
            confidence = max(probabilities) * 100
            sentiments = model.classes_

        # ----------------------------------------------------------
        # STEP 1: Show Cleaned Text
        # ----------------------------------------------------------
        st.subheader("🔹 Step 1: Text Cleaning")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Original Text:**")
            st.info(user_input)
        with col2:
            st.write("**Cleaned Text:**")
            st.success(cleaned_text)

        # ----------------------------------------------------------
        # STEP 2: Feature Extraction Visualization
        # ----------------------------------------------------------
        st.subheader("🔹 Step 2: TF-IDF Feature Extraction")
        feature_names = vectorizer.get_feature_names_out()
        nonzero_indices = vector.nonzero()[1]
        feature_data = {feature_names[i]: vector[0, i] for i in nonzero_indices[:20]}
        if feature_data:
            feature_df = pd.DataFrame(list(feature_data.items()), columns=["Feature", "TF-IDF Value"]).sort_values(by="TF-IDF Value", ascending=False)
            st.dataframe(feature_df)
        else:
            st.warning("No significant features found after cleaning.")

        # ----------------------------------------------------------
        # STEP 3: Sentiment Prediction
        # ----------------------------------------------------------
        st.subheader("🔹 Step 3: Model Prediction & Confidence Visualization")

        col1, col2 = st.columns([1, 1])
        with col1:
            st.metric(label="Predicted Sentiment", value=prediction.capitalize())
            st.metric(label="Confidence", value=f"{confidence:.2f}%")

        with col2:
            # Probability Bar Chart
            fig_bar, ax_bar = plt.subplots()
            ax_bar.bar(sentiments, probabilities, color=["#66c2a5", "#fc8d62", "#8da0cb"][:len(sentiments)])
            ax_bar.set_ylabel("Probability")
            ax_bar.set_title("Model Confidence per Sentiment")
            st.pyplot(fig_bar)

        # ----------------------------------------------------------
        # STEP 4: Probability Pie Chart
        # ----------------------------------------------------------
        st.subheader("🔹 Step 4: Probability Pie Chart")
        fig_pie, ax_pie = plt.subplots()
        ax_pie.pie(probabilities, labels=sentiments, autopct="%1.1f%%", startangle=90, colors=["#66c2a5", "#fc8d62", "#8da0cb"][:len(sentiments)])
        ax_pie.axis("equal")
        ax_pie.set_title("Sentiment Probability Distribution")
        st.pyplot(fig_pie)

        # ----------------------------------------------------------
        # STEP 5: Pipeline Visualization
        # ----------------------------------------------------------
        st.subheader("🔹 Step 5: Complete Workflow Overview")

        st.graphviz_chart('''
        digraph {
            rankdir=LR;
            node [shape=box, style="rounded,filled", color=lightblue2];
            A [label="Raw Text Input"];
            B [label="Text Cleaning (lowercase, remove stopwords)"];
            C [label="TF-IDF Vectorization"];
            D [label="Model Prediction (Logistic Regression)"];
            E [label="Final Sentiment Output"];
            A -> B -> C -> D -> E;
        }
        ''')

        st.success(f"✅ Final Sentiment: **{prediction.capitalize()}** (Confidence: {confidence:.2f}%)")

# ----------------------------------------------------------
# BULK ANALYSIS USING CSV
# ----------------------------------------------------------
st.header("📂 Bulk Sentiment Analysis (CSV Upload)")

uploaded_file = st.file_uploader("Upload a CSV file containing text data:", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write(f"✅ File uploaded successfully! Total rows: {len(df)}")

    text_col = st.selectbox("Select the column containing text:", df.columns)

    if st.button("⚙️ Run Bulk Sentiment Analysis"):
        with st.spinner("Processing all rows..."):
            df["Cleaned_Text"] = df[text_col].astype(str).apply(clean_text)
            X_vec = vectorizer.transform(df["Cleaned_Text"])
            df["Predicted Sentiment"] = model.predict(X_vec)
            probs = model.predict_proba(X_vec)
            df["Confidence (%)"] = probs.max(axis=1) * 100

        st.success("✅ Sentiment analysis complete!")

        st.subheader("🔹 Sample Predictions")
        st.dataframe(df[[text_col, "Cleaned_Text", "Predicted Sentiment", "Confidence (%)"]].head(10))

        # Visualizations for bulk sentiment
        st.subheader("📊 Sentiment Distribution")
        sentiment_counts = df["Predicted Sentiment"].value_counts()

        col1, col2 = st.columns(2)
        with col1:
            fig1, ax1 = plt.subplots()
            ax1.pie(sentiment_counts, labels=sentiment_counts.index, autopct="%1.1f%%", startangle=90)
            ax1.axis("equal")
            st.pyplot(fig1)
        with col2:
            fig2, ax2 = plt.subplots()
            sentiment_counts.plot(kind="bar", ax=ax2, color="skyblue")
            ax2.set_ylabel("Count")
            ax2.set_title("Sentiment Frequency")
            st.pyplot(fig2)

        csv_out = df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Full Results", data=csv_out, file_name="Bulk_Sentiment_Results.csv", mime="text/csv")

# ----------------------------------------------------------
# FOOTER
# ----------------------------------------------------------
st.markdown("---")
st.caption("💡 Developed using Streamlit, Scikit-learn & NLTK. Adaptable for any domain sentiment analysis — from product reviews to customer feedback.")
