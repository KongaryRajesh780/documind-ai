
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise SystemExit("API key not found. Check your .env file.")

try:
    client = genai.Client(api_key=api_key)
    models = client.models.list()

    print("Models supporting text generation:\n")

    found = False
    for model in models:
        actions = getattr(model, "supported_actions", None) or []
        if "generateContent" in actions:
            print(model.name)
            found = True

    if not found:
        print("No matching models found in the returned list.")

except Exception as error:
    print("Model listing failed.")
    print(type(error).__name__, str(error))
