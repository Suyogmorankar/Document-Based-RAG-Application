import json

# Load secrets
with open("config/config.json") as f:
    secrets = json.load(f)

# Access credentials
#OPENAI_API_KEY = secrets.get("OPENAI_API_KEY")

DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"
PDF_FILE = f"{DATA_DIR}/AutomationEdge_R7.0.0_User_Guide.pdf"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
