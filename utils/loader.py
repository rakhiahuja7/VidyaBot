from langchain_community.document_loaders import PyPDFDirectoryLoader

def load_documents(data_path):

    loader = PyPDFDirectoryLoader(data_path)

    documents = loader.load()

    print("=" * 50)
    print("Documents Loaded:", len(documents))

    if len(documents) > 0:
        print("First document:")
        print(documents[0].page_content[:300])

    print("=" * 50)

    return documents