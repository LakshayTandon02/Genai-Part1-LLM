import streamlit as st
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from pydantic import BaseModel
from typing import Optional, List

# -------------------- LOAD ENV --------------------
load_dotenv()

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Movie Extractor AI",
    page_icon="🎬",
    layout="wide"
)

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: white;
}

/* Main Container */
.main .block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

/* Title */
.title {
    text-align: center;
    font-size: 64px;
    font-weight: 800;
    background: linear-gradient(to right, #38bdf8, #8b5cf6, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 20px;
    margin-bottom: 40px;
}

/* Text Area */
textarea {
    background: rgba(15,23,42,0.85) !important;
    color: white !important;
    border-radius: 18px !important;
    border: 1px solid #334155 !important;
    padding: 16px !important;
    font-size: 16px !important;
}

/* Button */
.stButton button {
    width: 100%;
    border-radius: 16px;
    background: linear-gradient(to right, #3b82f6, #8b5cf6);
    color: white;
    font-size: 18px;
    font-weight: bold;
    padding: 14px;
    border: none;
    transition: 0.3s;
}

.stButton button:hover {
    transform: scale(1.02);
    box-shadow: 0px 0px 30px rgba(139,92,246,0.6);
}

/* Cards */
.card {
    background: rgba(15,23,42,0.75);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 25px;
    border-radius: 24px;
    backdrop-filter: blur(12px);
    margin-top: 20px;
}

/* Card Titles */
.card-title {
    color: #c084fc;
    font-size: 24px;
    font-weight: bold;
    margin-bottom: 15px;
}

/* Metrics */
.metric {
    background: rgba(255,255,255,0.04);
    padding: 18px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.06);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #020617;
}

/* Glow Effects */
.glow1 {
    position: fixed;
    width: 450px;
    height: 450px;
    background: rgba(59,130,246,0.18);
    filter: blur(120px);
    top: -100px;
    left: -100px;
    z-index: -1;
}

.glow2 {
    position: fixed;
    width: 450px;
    height: 450px;
    background: rgba(168,85,247,0.18);
    filter: blur(120px);
    bottom: -100px;
    right: -100px;
    z-index: -1;
}

</style>

<div class="glow1"></div>
<div class="glow2"></div>

""", unsafe_allow_html=True)

# -------------------- HEADER --------------------
st.markdown(
    '<div class="title">🎬 Movie Extractor AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Extract Movie Details using LangChain + Pydantic + Groq ⚡</div>',
    unsafe_allow_html=True
)

# -------------------- SIDEBAR --------------------
with st.sidebar:

    st.title("⚡ Features")

    st.markdown("""
    ✅ Movie Name  
    ✅ Genre Detection  
    ✅ Cast Extraction  
    ✅ Director Info  
    ✅ OTT Platform  
    ✅ Ratings & Reviews  
    ✅ AI Summary  
    """)

    st.divider()

    st.markdown("### 🎥 Example Input")

    st.info("""
    The movie Interstellar, directed by Christopher Nolan, stars Matthew McConaughey and Anne Hathaway.
    """)

# -------------------- PYDANTIC MODEL --------------------
class MovieInfo(BaseModel):
    movie_name: Optional[str] = None
    genre: Optional[str] = None
    cast: List[str] = []
    director: Optional[str] = None
    release_year: Optional[int] = None
    ott_platform: Optional[str] = None
    language: Optional[str] = None
    rating: Optional[str] = None
    summary: Optional[str] = None

# -------------------- MODEL --------------------
model = init_chat_model(
    "llama-3.1-8b-instant",
    model_provider="groq"
)

# -------------------- PARSER --------------------
parser = PydanticOutputParser(
    pydantic_object=MovieInfo
)

# -------------------- PROMPT TEMPLATE --------------------
prompt_template = ChatPromptTemplate.from_template(
    """
You are an AI assistant specialized in extracting movie-related information.

Extract the following details:

- Movie Name
- Genre
- Cast
- Director
- Release Year
- OTT Platform
- Language
- Rating or Reviews
- Summary

{format_instructions}

Paragraph:
{paragraph}
"""
)

# -------------------- INPUT --------------------
paragraph = st.text_area(
    "🎥 Enter Movie Paragraph",
    height=250,
    placeholder="Paste any movie paragraph here..."
)

# -------------------- BUTTON --------------------
if st.button("✨ Extract Movie Information"):

    if paragraph.strip() == "":
        st.warning("Please enter a paragraph first.")
    
    else:

        with st.spinner("Analyzing Movie Details... 🎬"):

            prompt = prompt_template.invoke({
                "paragraph": paragraph,
                "format_instructions": parser.get_format_instructions()
            })

            response = model.invoke(prompt)

            parsed_output = parser.parse(response.content)

        # -------------------- TOP METRICS --------------------
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(f"""
            <div class="metric">
                <h3>🎬 Movie</h3>
                <p>{parsed_output.movie_name}</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric">
                <h3>🎭 Genre</h3>
                <p>{parsed_output.genre}</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="metric">
                <h3>📅 Release</h3>
                <p>{parsed_output.release_year}</p>
            </div>
            """, unsafe_allow_html=True)

        # -------------------- MAIN OUTPUT --------------------
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📌 Extracted Information</div>

            <b>🎬 Movie Name:</b> {parsed_output.movie_name}<br><br>

            <b>🎭 Genre:</b> {parsed_output.genre}<br><br>

            <b>👨‍🎬 Director:</b> {parsed_output.director}<br><br>

            <b>📺 OTT Platform:</b> {parsed_output.ott_platform}<br><br>

            <b>🌐 Language:</b> {parsed_output.language}<br><br>

            <b>⭐ Rating:</b> {parsed_output.rating}<br><br>

            <b>📝 Summary:</b><br>
            {parsed_output.summary}

        </div>
        """, unsafe_allow_html=True)

        # -------------------- CAST --------------------
        st.markdown("""
        <div class="card">
            <div class="card-title">🎭 Cast Members</div>
        </div>
        """, unsafe_allow_html=True)

        cast_cols = st.columns(4)

        for i, actor in enumerate(parsed_output.cast):

            with cast_cols[i % 4]:
                st.markdown(f"""
                <div class="metric">
                    🎬<br><br>
                    <b>{actor}</b>
                </div>
                """, unsafe_allow_html=True)

# -------------------- FOOTER --------------------
st.markdown("<br><br>", unsafe_allow_html=True)

st.caption("Built with ❤️ using Streamlit + LangChain + Groq")