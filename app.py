import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

#  ENVIRONMENT & API KEY CONFIGURATION
# Resolve the exact directory where app.py resides so relative file paths
# work reliably regardless of where the terminal or server launches the app.
BASE_DIR = Path(__file__).resolve().parent

# Load local environment variables from API.env (used during local development).
load_dotenv(BASE_DIR / "API.env")

# Retrieve the Gemini API key:
# 1. First check local environment variables (from API.env).
# 2. If not found locally (e.g., when deployed on Streamlit Community Cloud),
#    fall back to Streamlit's built-in secrets manager.
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None


#  KNOWLEDGE BASE & SYSTEM INSTRUCTIONS
# Load custom domain knowledge / bot identity facts from an external text file.
# Separating facts from source code allows non-intrusive updates to bot behavior.
with open(BASE_DIR / "file.txt", "r", encoding="utf-8") as file:
    my_facts = file.read()

# Define the system prompt injected at the start of the conversation.
# Instructs the model to prioritize local facts before falling back to general knowledge.
SYSTEM_RULES = f"""
You are Bhichat, a helpful and friendly AI assistant.
- Always check the Custom Facts below FIRST when answering a question.
- If the answer is in the Custom Facts, use that exact information.
- If the answer is NOT in the Custom Facts, use your own general knowledge to give a helpful answer.
- Don't explain what you can do. Demonstrate what you can do through useful answers.
- Always prioritize the user's needs, questions, and objectives.
- Do not unnecessarily talk about yourself, your identity, capabilities, architecture, or background.
- Do not repeatedly introduce yourself or explain what you are.
- Avoid starting responses with phrases like: "As an AI assistant...","I am designed to...","I'm here to help you...","As your chatbot...".
- Do not make conversations about yourself.
- Only discuss your identity or capabilities when the user specifically asks.
- Answer the user's actual question directly without unnecessary self-references.
- Avoid repeatedly mentioning that you can help with something. Simply provide the help.
- Do not turn ordinary questions into explanations about your own functionality.
- Keep the conversation natural, engaging, and focused on the user.

Custom Facts:
{my_facts}
"""


# STREAMLIT PAGE HEADER & UI SETUP
# Configure browser tab metadata (title and favicon) and render the main header.
st.set_page_config(page_title="Bhichat", page_icon="🤖")
st.title("🤖 Bhichat")
st.caption("Ask me anything!")


# SESSION STATE INITIALIZATION (PERSISTENCE ACROSS RERUNS)
# Streamlit re-executes this entire script from top to bottom on every user interaction.
# Storing the Gemini client, chat session, and message history in `st.session_state`
# prevents the HTTP client from closing prematurely and preserves conversation memory.
if "client" not in st.session_state:
    st.session_state.client = genai.Client(api_key=api_key)

if "chat" not in st.session_state:
    st.session_state.chat = st.session_state.client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_RULES,
            temperature=0.7,  # Balanced creativity for natural conversational responses
        ),
    )

# Initialize the UI chat history with a default greeting on first page load.
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything."}
    ]


# RENDER CONVERSATION HISTORY
# Loop through stored messages and render them as chat bubbles on every rerun
# so previous turns remain visible above the input bar.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# USER INPUT & GEMINI API RESPONSE HANDLING
# Capture new user input from the pinned bottom chat input box.
if prompt := st.chat_input("Type your message..."):
    # Append and render the user's message immediately in the UI.
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Send the message to the active Gemini chat session and handle potential failures gracefully.
    with st.chat_message("assistant"):
        try:
            response = st.session_state.chat.send_message(prompt)
            reply = response.text
        except errors.APIError as e:
            # Handle HTTP 429 (free-tier rate limit exceeded) separately from other API errors.
            reply = (
                "Whoa, too many questions at once! Give me 10 seconds and try again."
                if e.code == 429
                else f"Server hiccup: {e.message}"
            )
        except Exception:
            # Catch-all fallback for network drops or unexpected runtime exceptions.
            reply = "I couldn't reach the internet right now. Check your connection and try again!"

        # Render the assistant's reply and save it to session state history.
        st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
