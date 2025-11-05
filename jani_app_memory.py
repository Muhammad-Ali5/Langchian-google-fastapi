import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory

# Load environment variables
load_dotenv()
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.6,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# Streamlit UI
st.set_page_config(page_title="Jani Chatbot 🧠", layout="centered")
st.title("💬 Jani Chatbot with Memory (Gemini + LangChain)")

# Memory setup
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)

# Conversation Chain with memory
conversation = ConversationChain(
    llm=llm,
    memory=st.session_state.memory,
    verbose=False
)

# Input from user
user_input = st.text_input("You:", key="user_input")

if user_input:
    response = conversation.run(user_input)

# Show conversation history
if st.session_state.memory:
    for msg in st.session_state.memory.chat_memory.messages:
        sender = "🧍‍♂️ You" if msg.type == "human" else "🤖 Gemini"
        st.markdown(f"**{sender}:** {msg.content}")

# Footer
st.markdown("---")