
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise SystemExit(
        "API key not found. Check your .env file location and name."
    )

try:
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Reply with exactly: DocuMind API test successful."
    )

    print("Gemini API connection successful!")
    print(response.text)

except Exception as error:
    print("Gemini API test failed.")
    print(type(error).__name__, str(error))
