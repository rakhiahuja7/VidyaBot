"""
Central configuration file for VidyaBot.

Keeping all configurable values in one place
makes the project easier to maintain.
"""

# ==============================
# Google Models
# ==============================

LLM_MODEL = "gemini-2.5-flash"


# ==============================
# Text Splitter
# ==============================

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 200

# ==============================
# Retriever
# ==============================

TOP_K = 3

# ==============================
# Chroma
# ==============================

VECTOR_DB_PATH = "embeddings"

# ==============================
# Data Folder
# ==============================

DATA_PATH = "data"

# ==============================
# Logs
# ==============================

LOG_FILE = "logs/app.log"