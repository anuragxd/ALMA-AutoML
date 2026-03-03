import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    MAX_ITERATIONS = 5
    TIMEOUT_SECONDS = 60
    # Thresholds: The agent stops if it hits these scores
    CLF_THRESHOLD_F1 = 0.85
    REG_THRESHOLD_R2 = 0.80