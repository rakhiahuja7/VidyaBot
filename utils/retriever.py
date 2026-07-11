from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import VECTOR_DB_PATH

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=VECTOR_DB_PATH,
    embedding_function=embedding
)


def get_retriever():

    return db.as_retriever(
        search_kwargs={"k": 3}
    )


def get_vector_db():
    """
    Returns Chroma database.
    Used by Query Guardrail.
    """

    return db