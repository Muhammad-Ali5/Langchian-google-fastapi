import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment
load_dotenv()
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.6,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# Streamlit UI
st.set_page_config(page_title="Jani Chatbot 🥰", layout="centered")
st.title(" Jani Chatbot (Streamlit + Gemini)")

# Setup session memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# User input
user_input_text = st.text_input("You:", key="user_input")

if user_input_text:
    st.session_state.chat_history.append(("human", user_input_text))

    # Gemini messages
    messages = [
        ("system", "You are a helpful assistant. Be kind and concise."),
        ("human", user_input_text),
    ]

    response = llm.invoke(messages)
    st.session_state.chat_history.append(("ai", response.content))

# Display chat history
for sender, msg in st.session_state.chat_history:
    if sender == "human":
        st.markdown(f"**🧍‍♂️ You:** {msg}")
    else:
        st.markdown(f"**🤖 Gemini:**")
        st.markdown(msg, unsafe_allow_html=True)
