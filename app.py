from sentence_transformers import SentenceTransformer, util
import streamlit as st
import fitz
import re

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Resume Screener AI", page_icon="📄", layout="wide")

# ------------------ MODEL ------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
h1, h2, h3 {
    color: #00ffcc;
}
.stButton>button {
    background-color: #00ffcc;
    color: black;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: bold;
}
.stButton>button:hover {
    background-color: #00cc99;
}
</style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.title("🚀 Resume Screener + JD Matcher")
st.markdown("### AI-powered similarity checker using embeddings")

st.divider()

# ------------------ INPUT SECTION ------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Upload Resume")
    resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

with col2:
    st.subheader("📋 Upload Job Description")
    jd_file = st.file_uploader("Upload JD (PDF)", type=["pdf"])

# ------------------ TEXT CLEANING ------------------
def text_cleaning(text: str):
    text = text.lower()
    clean_text = re.sub(r'[^\w\s]', '', text)
    return clean_text

# ------------------ TEXT EXTRACTION ------------------
def extract_text(file):
    text = ""
    doc = fitz.open(stream=file.read(), filetype="pdf")
    for page in doc:
        text += page.get_text()
    return text

# ------------------ PROCESS ------------------
if resume_file and jd_file:

    with st.spinner("🔍 Extracting & Processing Text..."):
        resume_text = extract_text(resume_file)
        jd_text = extract_text(jd_file)

        resume_text = text_cleaning(resume_text)
        jd_text = text_cleaning(jd_text)

    st.success("✅ Files processed successfully!")

    # ------------------ BUTTON ------------------
    if st.button("💡 Calculate Match Score"):

        with st.spinner("🤖 Analyzing with AI..."):

            # Embeddings
            resume_emb = model.encode(resume_text, convert_to_tensor=True)
            jd_emb = model.encode(jd_text, convert_to_tensor=True)

            # Similarity
            score = util.cos_sim(resume_emb, jd_emb).item()

        # ------------------ RESULT ------------------
        st.divider()
        st.subheader("📊 Match Result")

        colA, colB = st.columns([1, 2])

        with colA:
            st.metric(label="Match Score", value=f"{score * 100:.2f}%")

        with colB:
            st.progress(score)

        # ------------------ FEEDBACK ------------------
        if score > 0.7:
            st.success("🔥 Strong Match! You are a great fit for this role.")
            st.balloons()
        elif score > 0.4:
            st.warning("⚠️ Moderate Match. Improve your resume with relevant skills.")
        else:
            st.error("❌ Low Match. Add more relevant skills & experience.")

        # ------------------ INSIGHT SECTION ------------------
        st.divider()
        st.subheader("🧠 Insight")

        st.info("""
        💡 Tip:
        - Add keywords from JD into your resume  
        - Highlight relevant projects  
        - Improve skill alignment  
        """)

else:
    st.info("👆 Upload both Resume and Job Description to get started")