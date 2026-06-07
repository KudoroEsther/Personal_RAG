import os
from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import DOCUMENTS_DIR


def load_documents(data_path: Path = DOCUMENTS_DIR):
    documents = []
    for file_name in os.listdir(data_path):
        file_path = data_path / file_name

        if file_name.endswith(".txt"):
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents.extend(loader.load())

        elif file_name.endswith(".pdf"):
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())

    return documents


def create_chunks(documents, chunk_size: int = 400, chunk_overlap: int = 50):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return text_splitter.split_documents(documents)
