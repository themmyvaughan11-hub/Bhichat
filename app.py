import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / "API.env")

# Grab key safely from API.env (on your PC) OR Streamlit Secrets (when online)
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

client = genai.Client(api_key=api_key)


with open(BASE_DIR / "file.txt", "r", encoding="utf-8") as file:
    my_facts = file.read()

SYSTEM_RULES = f"""
You are Bhichat, a helpful and friendly AI assistant.
- Always check the Custom Facts below FIRST when answering a question.
- If the answer is in the Custom Facts, use that exact information.
- If the answer is NOT in the Custom Facts, use your own general knowledge to give a helpful answer.

Custom Facts:
{my_facts}
"""

st.set_page_config(page_title="Bhichat", page_icon="🤖")
st.title("🤖 Bhichat")
st.caption("Ask me anything!")

# Keep BOTH the client and the chat session alive across browser clicks
if "client" not in st.session_state:
    st.session_state.client = genai.Client(api_key=api_key)

if "chat" not in st.session_state:
    st.session_state.chat = st.session_state.client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_RULES,
            temperature=0.7,
        ),
    )

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything."}
    ]

# Display previous messages on screen
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input box at the bottom of the screen
if prompt := st.chat_input("Type your message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            response = st.session_state.chat.send_message(prompt)
            reply = response.text
        except errors.APIError as e:
            reply = "Whoa, too many questions at once! Give me 10 seconds and try again." if e.code == 429 else f"Server hiccup: {e.message}"
        except Exception:
            reply = "I couldn't reach the internet right now. Try again!"

        st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
