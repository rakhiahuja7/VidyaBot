import logging
import os

from config import LOG_FILE


# Create logs folder if it doesn't exist
os.makedirs("logs", exist_ok=True)


logging.basicConfig(

    filename=LOG_FILE,

    level=logging.INFO,

    format="%(asctime)s - %(levelname)s - %(message)s"

)


logger = logging.getLogger(__name__)