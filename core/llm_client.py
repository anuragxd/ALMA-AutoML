import json
import re
import time
import logging
from groq import Groq, APITimeoutError, APIConnectionError
from config import Config

class LLMClient:
    def __init__(self, model_name="llama-3.3-70b-versatile"):
        # FIX 1: Explicitly increase the timeout (default is usually 10s, increasing to 60s)
        self.client = Groq(api_key=Config.GROQ_API_KEY, timeout=60.0)
        self.model_name = model_name

    def generate_json(self, system_prompt: str, user_prompt: str, max_retries: int = 3) -> dict:
        # FIX 2: Wrap the API call in a retry loop
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    model=self.model_name,
                    response_format={"type": "json_object"}
                )
                
                raw_content = response.choices[0].message.content
                return self._extract_json(raw_content)
                
            except (APITimeoutError, APIConnectionError) as e:
                logging.warning(f"Network error on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff (sleeps 1s, then 2s)
                else:
                    logging.error("Max retries reached. Groq API is unreachable.")
                    raise e
            except Exception as e:
                # Catch other random API errors
                logging.error(f"Unexpected Groq API error: {e}")
                raise e

    def _extract_json(self, text: str) -> dict:
        """Defensively parse JSON out of potential markdown wrappers."""
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
            if match:
                return json.loads(match.group(1))
            raise ValueError(f"Could not parse valid JSON from LLM output: {text}")