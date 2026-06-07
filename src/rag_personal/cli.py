from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage

from .rag_chain import get_rag_chain


def run_cli():
    rag_chain = get_rag_chain()
    chat_history = []

    print("Esther Kudoro Personal Assistant \nType either 'exit' or 'quit' to stop the program.")

    while True:
        question = input("You: ")
        if question.lower() in ["exit", "quit"]:
            break

        answer = rag_chain.invoke({
            "question": question,
            "chat_history": chat_history,
        })

        print(f"\nUser: {question}")
        print(f"Assistant: {answer}\n")

        chat_history.extend([
            HumanMessage(content=question),
            AIMessage(content=answer),
        ])
