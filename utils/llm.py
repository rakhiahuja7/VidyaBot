"""
Loads the Gemini LLM.
"""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from config import LLM_MODEL

load_dotenv()


def load_llm():
    """
    Returns a configured Gemini LLM.
    """

    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3
    )