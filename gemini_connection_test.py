"""Standalone Gemini API connection test for the Machine Health Intelligence Agent.

Loads GEMINI_API_KEY and optional GEMINI_MODEL via the shared resolver in
src.gemini_explainer and sends a single test prompt using bounded HTTP timeout
and retry settings without ever printing secrets.
"""

import os
from pathlib import Path
import sys

from google import genai
from google.genai import errors

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gemini_explainer import build_gemini_http_options, resolve_gemini_model

TEST_PROMPT = "Explain predictive maintenance in electric motors in two simple sentences."


def main():
    """Load GEMINI_API_KEY from .env, call Gemini once, and print only the response."""
    env_path = PROJECT_ROOT / ".env"
    model_name = resolve_gemini_model(env_path=env_path)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        print("Error: GEMINI_API_KEY was not found in .env. Please check your .env file.")
        sys.exit(1)

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=build_gemini_http_options(),
        )
        response = client.models.generate_content(
            model=model_name,
            contents=TEST_PROMPT,
        )
    except errors.APIError as exc:
        print(f"Gemini API error (status {exc.code}): request could not be completed.")
        sys.exit(1)
    except Exception as exc:
        print(f"Connection test failed ({type(exc).__name__}).")
        sys.exit(1)

    if not response.text:
        print("Error: Gemini API returned an empty text response.")
        sys.exit(1)

    print(response.text.strip())


if __name__ == "__main__":
    main()
