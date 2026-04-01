from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

vectorstore = None


def build_vectorstore(file, api_key: str) -> str:
    global vectorstore

    if file is None:
        return "No file uploaded."

    if not api_key:
        return "No API key provided."

    try:
        loader = PyPDFLoader(file.name)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_documents(documents)

        embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        vectorstore = FAISS.from_documents(chunks, embeddings)

        return f"PDF loaded successfully. {len(chunks)} chunks indexed."
    except Exception as e:
        return f"Error processing PDF: {e}"


def get_vectorstore():
    return vectorstore
