import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# ENVIRONMENT & API KEY CONFIGURATION
# Resolve the exact directory where Bhichat.py resides so relative file paths
# work reliably regardless of where the terminal launches the script.
BASE_DIR = Path(__file__).resolve().parent

# Load local environment variables from API.env inside that folder.
load_dotenv(BASE_DIR / "API.env")

# Initialize the Gemini client using the API key stored in the environment.
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# KNOWLEDGE BASE & SYSTEM INSTRUCTIONS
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


# CHAT SESSION INITIALIZATION
# Start a stateful Gemini chat session that retains conversation history across turns.
chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_RULES,
        temperature=0.7,  # Balanced creativity for natural conversational responses
    ),
)


# INTERACTIVE TERMINAL CHAT LOOP & ERROR HANDLING
# Display initial greeting in the console before entering the conversation loop.
print("Bhichat: Hi! Ask me anything.")

while True:
    # Capture user input from the terminal.
    user_input = input("You: ")

    # Check if the user entered any exit keyword (case-insensitive) to end the session.
    if user_input.lower().strip() in [
        "quit",
        "exit",
        "goodbye",
        "bye",
        "that's all",
        "done",
    ]:
        print("Bhichat: Goodbye!,Take care and have a wonderful day")
        break

    # Skip empty/whitespace-only inputs to avoid wasting API requests.
    if not user_input.strip():
        continue

    # Send the message to the active Gemini chat session and handle failures gracefully.
    try:
        response = chat.send_message(user_input)
        print(f"Bhichat: {response.text}\n")

    except errors.APIError as e:
        # Handle HTTP 429 (free-tier rate limit exceeded) separately from other API errors.
        if e.code == 429:
            print(
                "Bhichat: Whoa, too many questions at once! Give me 10 seconds and try again.\n"
            )
        else:
            print(
                f"Bhichat: Google's servers had a hiccup ({e.message}). Try asking again!\n"
            )

    except Exception:
        # Catch-all fallback for network drops or unexpected runtime exceptions.
        print(
            "Bhichat: I couldn't reach the internet right now. Check your connection and try again!\n"
        )