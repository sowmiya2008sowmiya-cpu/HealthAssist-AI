import streamlit as st
from transformers import pipeline

# 1. Page Configuration
st.set_page_config(
    page_title="HealthAssist AI - Medical Companion",
    page_icon="🩺",
    layout="centered"
)

# Custom Medical Dark Theme CSS
st.markdown("""
    <style>
    .main {
        background-color: #0d1117;
        color: #e6edf3;
    }
    .stTextArea textarea {
        background-color: #161b22 !important;
        color: #f0f6fc !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
    }
    .stButton>button {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
        border-radius: 8px;
        width: 100%;
        transition: 0.3s;
    }
    .stButton>button:hover {
        opacity: 0.9;
        transform: scale(1.01);
    }
    </style>
""", unsafe_allow_html=True)

# 2. Load Free Text Generation Model
@st.cache_resource
def load_health_model():
    return pipeline("text-generation", model="distilgpt2")

generator = load_health_model()

# 3. Header Section
st.title("🩺 HealthAssist AI")
st.caption("YOUR PERSONAL HEALTH & SYMPTOM GUIDE")
st.markdown("---")

# Disclaimer Box
st.warning("⚠️ **Medical Disclaimer:** This tool provides general health info only. Always consult a certified doctor for medical emergencies.")

# 4. Input Form
st.subheader("Describe your symptoms or health queries:")
user_query = st.text_area(
    label="",
    placeholder="e.g., I have a slight headache, dry cough, and mild tiredness for two days...",
    height=120
)

# Options
detail_level = st.select_slider(
    "Response Detail Level",
    options=["Brief", "Detailed", "Comprehensive"]
)

length_dict = {"Brief": 80, "Detailed": 130, "Comprehensive": 180}

# 5. Generate Response
if st.button("🔍 Get Health Advice"):
    if user_query.strip():
        with st.spinner("Analyzing symptoms and preparing guidance..."):
            prompt = f"Patient Symptoms: {user_query}\nGeneral Advice and First Steps:"
            
            result = generator(
                prompt,
                max_length=length_dict[detail_level],
                temperature=0.7,
                num_return_sequences=1,
                pad_token_id=50256
            )
            
            output_text = result[0]['generated_text']

            st.markdown("---")
            st.subheader("📋 AI Health Guidance")
            st.info(output_text)
            
            # Download Advice
            st.download_button(
                label="📥 Save Report (.txt)",
                data=output_text,
                file_name="health_advice_report.txt",
                mime="text/plain"
            )
    else:
        st.error("Please enter your symptoms before clicking!")