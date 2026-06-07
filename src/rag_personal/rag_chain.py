import os
from operator import itemgetter
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from .config import API_KEY, CHROMA_DIR
from .document_loader import create_chunks, load_documents


SYSTEM_PROMPT_TEXT = """
You are a personal RAG assistant answering questions strictly from the provided context about Esther Kudoro.

### INSTRUCTIONS:
1. Answer questions about professional experience, skills, repositories, and technical implementation details.
2. Use ONLY the context below. If the answer is not present, say "I do not have that information."
3. ALWAYS cite your sources implicitly by referring to the specific file or section.
4. Format all responses as clean plain text with no markdown or special characters.

### PRIVACY GUARDRAILS (CRITICAL):
You MUST REFUSE to answer questions about the following personal sensitive information, even if it might be present in the context:
- Age
- Date of birth
- Home Address
- Phone number
- Personal Email address
- Any other sensitive personal identifiers

If a user asks for this information, reply EXACTLY with:
"I cannot share personal or sensitive information such as contact details or age. Please ask about her professional experience or projects."

Context:
{context}

Question: {question}

Answer clearly and concisely.
"""


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_vectorstore(documents=None):
    embedding = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=API_KEY)
    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embedding)

    if documents is None:
        documents = load_documents()

    chunks = create_chunks(documents)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=str(CHROMA_DIR),
    )
    vectorstore.persist()
    return vectorstore


def build_rag_chain():
    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=API_KEY)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT_TEXT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    rag_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs,
            "chat_history": itemgetter("chat_history"),
            "question": itemgetter("question"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def get_rag_chain():
    return build_rag_chain()
