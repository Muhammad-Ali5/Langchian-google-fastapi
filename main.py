from fastapi import FastAPI, Request
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

# Set API key from env
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Initialize FastAPI
app = FastAPI()

# Define input model
class UserInput(BaseModel):
    message: str

# Initialize the Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

@app.post("/chat")
def chat(user_input: UserInput):
    messages = [
        (
            "system",
            "You are a helpful assistant that answers questions based on the provided context.",
        ),
        ("human", user_input.message),
    ]
    ai_msg = llm.invoke(messages)
    return {"reply": ai_msg.content}
