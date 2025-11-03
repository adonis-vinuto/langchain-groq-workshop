from langchain_groq import ChatGroq
from ..config import getenv


def get_llm(model: str | None = None, temperature: float = 0) -> ChatGroq:
    return ChatGroq(
        api_key=getenv("GROQ_API_KEY"),
        model=model or getenv("GROQ_MODEL", "llama3-70b-8192"),
        temperature=temperature,
    )
