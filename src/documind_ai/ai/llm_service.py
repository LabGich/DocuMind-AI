from openai import OpenAI

from documind_ai.core.config import get_settings

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def generate_response(
    prompt: str,
    instructions: str = (
        "You are DocuMind AI, a helpful document intelligence assistant."
    ),
) -> str:
    """Generate a response using Google's Gemini API
    through the OpenAI-compatible Python SDK"""

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    settings = get_settings()

    client = OpenAI(
        api_key=settings.gemini_api_key,
        base_url=GEMINI_BASE_URL,
        max_retries=5,
        timeout=60.0,
    )

    response = client.chat.completions.create(
        model=settings.gemini_model,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ],
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    return answer
