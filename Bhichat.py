import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# Always look in the exact same folder where Bhichat.py lives
BASE_DIR = Path(__file__).resolve().parent

# Load secret variables from API.env inside that folder
load_dotenv(BASE_DIR / "API.env")

# Grab the key safely from the .env file
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# Read your custom facts from file.txt
with open("file.txt", "r", encoding="utf-8") as file:
    my_facts = file.read()
#The basic rules that Bhichat must always follow 
SYSTEM_RULES = f"""
You are Bhichat, a helpful and friendly AI assistant.
- Always check the Custom Facts below FIRST when answering a question.
- If the answer is in the Custom Facts, use that exact information.
- If the answer is NOT in the Custom Facts, use your own general knowledge to give a helpful answer.

Custom Facts:
{my_facts}
"""

chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_RULES,
        temperature=0.7,
    ),
)

print("Bhichat: Hi! Ask me anything.")

while True:
    user_input = input("You: ")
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

    if not user_input.strip():
        continue

    try:
        response = chat.send_message(user_input)
        print(f"Bhichat: {response.text}\n")

    except errors.APIError as e:
        if e.code == 429:
            print(
                "Bhichat: Whoa, too many questions at once! Give me 10 seconds and try again.\n"
            )
        else:
            print(
                f"Bhichat: Google's servers had a hiccup ({e.message}). Try asking again!\n"
            )

    except Exception:
        print(
            "Bhichat: I couldn't reach the internet right now. Check your connection and try again!\n"
        )
