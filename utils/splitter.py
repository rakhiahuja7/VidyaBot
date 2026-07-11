# Import RecursiveCharacterTextSplitter from LangChain.
# It is used to divide large documents into smaller chunks.
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE
from config import CHUNK_OVERLAP

def split_documents(documents):
    """
    Splits LangChain Document objects into smaller chunks.

    Args:
        documents (list): List of LangChain Document objects.

    Returns:
        list: List of smaller Document chunks.
    """

    # Create a text splitter object.
    # chunk_size = Maximum number of characters in one chunk.
    # chunk_overlap = Number of characters repeated between consecutive chunks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = text_splitter.split_documents(documents)

    print("=" * 50)
    print("Chunks Created:", len(chunks))
    print("=" * 50)

    return chunks