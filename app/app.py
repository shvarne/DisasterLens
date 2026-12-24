
import streamlit as st
import joblib
import re
import html
import os

st.write("DisasterLens app started successfully!")

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="DisasterLens | AI Classifier",
    page_icon="🌍",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #17243a);
    color: #f1f5f9;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
}

.hero {
    text-align: center;
    padding: 30px 15px;
}

.hero h1 {
    font-size: 3.2rem;
    font-weight: 800;
    color: #60a5fa;
    margin-bottom: 5px;
}

.hero p {
    color: #cbd5e1;
    font-size: 1.1rem;
}

.section-card {
    background: #1e293b;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #334155;
    margin: 15px 0;
}

.result-card {
    background: #123c38;
    border: 1px solid #34d399;
    padding: 25px;
    border-radius: 16px;
    margin-top: 20px;
}

.result-card h2 {
    color: #6ee7b7;
    font-size: 1.7rem;
}

.metric-card {
    background: #1e293b;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
}

.metric-value {
    color: #60a5fa;
    font-size: 1.8rem;
    font-weight: bold;
}

.metric-label {
    color: #cbd5e1;
    font-size: 0.9rem;
}

.stTextArea textarea {
    background-color: #263449;
    color: white;
    border-radius: 12px;
}

.stButton > button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: #1d4ed8;
    color: white;
    border: none;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_resource
def load_models():
    model = joblib.load(
        os.path.join(BASE_DIR, "models", "disasterlens_model.pkl")
    )
    vectorizer = joblib.load(
        os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
    )
    return model, vectorizer


model, vectorizer = load_models()


# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = html.unescape(str(text))
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'\brt\b\s*:?', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---------------- CATEGORY DESCRIPTIONS ----------------
category_descriptions = {
    "rescue_volunteering_or_donation_effort":
        "Posts about rescue operations, volunteers and donation efforts.",

    "other_relevant_information":
        "Other useful information related to the disaster.",

    "sympathy_and_support":
        "Messages expressing sympathy, solidarity and emotional support.",

    "infrastructure_and_utility_damage":
        "Reports of damage to roads, buildings, electricity and utilities.",

    "injured_or_dead_people":
        "Information about people injured, missing due to casualties or deceased.",

    "not_humanitarian":
        "Posts that do not contain relevant humanitarian information.",

    "caution_and_advice":
        "Safety warnings, precautions and disaster-related advice.",

    "displaced_people_and_evacuations":
        "Information about displaced people, shelters and evacuations.",

    "requests_or_urgent_needs":
        "Requests for emergency supplies, assistance or urgent help.",

    "missing_or_found_people":
        "Information about missing or located individuals."
}


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>DisasterLens</h1>
    <p>AI-Powered Humanitarian Disaster Tweet Classification</p>
    <p>Turning social media information into meaningful humanitarian insights.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- METRICS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">10</div>
        <div class="metric-label">Humanitarian Categories</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">74.55%</div>
        <div class="metric-label">Test Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">Linear SVM</div>
        <div class="metric-label">Selected ML Model</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- INPUT SECTION ----------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)

st.subheader("Analyze a Disaster-Related Tweet")

st.write(
    "Enter a social media post below to identify its "
    "humanitarian information category."
)

tweet = st.text_area(
    "Tweet text",
    placeholder="Example: Volunteers are distributing food and water to flood victims...",
    height=130,
    label_visibility="collapsed",
    key="tweet_input"
)
col1, col2 = st.columns(2)

def clear_tweet():
    st.session_state["tweet_input"] = ""

with col1:
    analyze = st.button("Analyze Tweet", use_container_width=True)

with col2:
    st.button("Clear", use_container_width=True, on_click=clear_tweet)

st.markdown('</div>', unsafe_allow_html=True)


# ---------------- PREDICTION ----------------
if analyze:

    if not tweet.strip():
        st.warning("Please enter a tweet before analyzing.")

    else:
        cleaned_tweet = clean_text(tweet)

        if not cleaned_tweet:
            st.warning("Please enter meaningful tweet text.")
        else:
            tweet_vector = vectorizer.transform([cleaned_tweet])
            prediction = model.predict(tweet_vector)[0]

            readable_category = prediction.replace("_", " ").title()
            description = category_descriptions.get(
                prediction,
                "Humanitarian information category."
            )

            st.markdown(f"""
            <div class="result-card">
                <p style="color:#a7f3d0; font-weight:600;">
                    ANALYSIS COMPLETE
                </p>
                <h2>{html.escape(readable_category)}</h2>
                <p style="color:#d1fae5;">
                    {html.escape(description)}
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.caption(
                "Prediction generated using the trained TF-IDF "
                "and Linear SVM pipeline."
            )


# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#94a3b8;'>"
    "DisasterLens | Machine Learning Project | HumAID Dataset"
    "</p>",
    unsafe_allow_html=True
)
