import re
import os
import sys
import json
from google import genai
from pathlib import Part
from typing import Any
from langchain_core.documents import Document
from pydantic import SecretStr

INTENT_CLASSIFICAITON_PROMPT = """insert the prompt here"""

def classifyQuery(query: str) -> dict[str, Any]:
    """Classify the query into intent and extract relevant information."""
    client = genai.Client()

    prompt = INTENT_CLASSIFICAITON_PROMPT.format(query=query)
    response = client.generate(
        model="gemini-2.5-flash",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        config=genai.types.GenerateConfig(
            response_mime_type="application/json",
            temperature=0,
        )
    )
    category = getattr(response).strip().lower()

    if category == "explaination":
        return {}
    elif category == "note identifcation":
        return {}
    elif category == "":
        return {}
    elif category == "conversational":
        return {}
    
REVIEW_REFINE_PROMPT = """insert agentic prompt that takes first response and redrafts it"""

def reviewRefine(query: str, draft_response: str, context: str) -> str:
    client = genai.Client()

    prompt = REVIEW_REFINE_PROMPT.format(query=query, draft=draft_response, context=context)
    response = client.generate(
        model="gemini-2.5-flash",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        config=genai.types.GenerateConfig(
            response_mime_type="application/json",
            temperature=0,
        )
    )

    improved_response = getattr(response).strip()
    return improved_response