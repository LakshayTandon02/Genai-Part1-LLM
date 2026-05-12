import streamlit as st
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# -------------------- LOAD ENV --------------------
load_dotenv()

# -------------------- MODEL --------------------
model = init_chat_model(
    "llama-3.1-8b-instant",
    model_provider="groq"
)

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: white;
}

/* Main Container */
.main .block-container {
    padding-top: 2rem;
    max-width: 850px;
}

/* Title */
.title {
    text-align: center;
    font-size: 52px;
    font-weight: 800;
    background: linear-gradient(to right, #38bdf8, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 35px;
    font-size: 18px;
}

/* User Chat Bubble */
[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-user"]) {
    background: rgba(59,130,246,0.15);
    border: 1px solid rgba(59,130,246,0.25);
    border-radius: 18px;
    padding: 14px;
    margin-bottom: 12px;
    backdrop-filter: blur(10px);
}

/* AI Chat Bubble */
[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-assistant"]) {
    background: rgba(168,85,247,0.12);
    border: 1px solid rgba(168,85,247,0.25);
    border-radius: 18px;
    padding: 14px;
    margin-bottom: 12px;
    backdrop-filter: blur(10px);
}

/* Input Box */
[data-testid="stChatInput"] {
    position: fixed;
    bottom: 20px;
    left: 50%;
    transform: translateX(-50%);
    width: 65%;
}

/* Input Area */
[data-testid="stChatInput"] textarea {
    background: rgba(15,23,42,0.9) !important;
    color: white !important;
    border-radius: 16px !important;
    border: 1px solid #334155 !important;
    padding: 12px !important;
    font-size: 16px !important;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-thumb {
    background: #475569;
    border-radius: 10px;
}

/* Glow Effect */
.glow {
    position: fixed;
    width: 500px;
    height: 500px;
    background: rgba(59,130,246,0.15);
    filter: blur(120px);
    z-index: -1;
    top: -100px;
    left: -100px;
}

.glow2 {
    position: fixed;
    width: 500px;
    height: 500px;
    background: rgba(168,85,247,0.12);
    filter: blur(120px);
    z-index: -1;
    bottom: -120px;
    right: -100px;
}

</style>

<div class="glow"></div>
<div class="glow2"></div>

""", unsafe_allow_html=True)

# -------------------- HEADER --------------------
st.markdown(
    '<div class="title">🤖 Funny AI Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Powered by Groq + LangChain ⚡</div>',
    unsafe_allow_html=True
)

# -------------------- SESSION STATE --------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="You are a funny AI assistant")
    ]

# -------------------- DISPLAY CHATS --------------------
for msg in st.session_state.messages:

    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)

    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# -------------------- CHAT INPUT --------------------
prompt = st.chat_input("Ask me anything...")

if prompt:

    # USER MESSAGE
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    # AI RESPONSE
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):
            response = model.invoke(
                st.session_state.messages
            )

            st.markdown(response.content)

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )