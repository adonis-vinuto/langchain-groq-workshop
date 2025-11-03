from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage

from ..config import getenv

from .agents.math_teacher import responder as math_responder
from .agents.history_teacher import responder as history_responder
from .agents.base_agent import responder as base_responder

router_llm = ChatGroq(
    api_key=getenv("GROQ_API_KEY"),
    model=getenv("GROQ_MODEL", "llama3-70b-8192"),
    temperature=0,
)

ROUTER_SYSTEM_PROMPT = """
Você é o ROTEADOR DA ESCOLA.
Sua tarefa é LER a pergunta do aluno e dizer para QUAL agente ela deve ser enviada.

REGRAS:
- Se for sobre contas, operações, números, porcentagens, "quanto é" → responda exatamente: math
- Se for sobre eventos históricos, datas, "quando foi", "o que aconteceu" → responda exatamente: history
- Qualquer outra coisa (secretaria, dúvidas gerais, oi, matrícula, elogio, assunto aleatório) → responda exatamente: base

IMPORTANTE:
- Responda com UMA única palavra: math, history ou base.
- Não explique. Não escreva frases. Não escreva nada além da palavra.
"""

router_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", ROUTER_SYSTEM_PROMPT),
        ("human", "{user_input}"),
    ]
)

router_agent = router_prompt | router_llm

ALLOWED_ROUTES = {"math", "history", "base"}

def _guess_destination(user_text: str) -> str:
    """Usa o LLM para decidir o destino."""
    try:
        result = router_agent.invoke({"user_input": user_text})
    except Exception as e:
        print(f"⚠️ Erro no router LLM: {e}")
        return "base"

    if isinstance(result, AIMessage):
        raw = (result.content or "").strip().lower()
    else:
        raw = str(result).strip().lower()

    if raw in ALLOWED_ROUTES:
        return raw

    return "base"


def handle_user_message(user_text: str) -> tuple[str, str]:
    """Recebe o texto do usuário, decide o agente, chama o agente e devolve (nome_do_agente, resposta)"""
    
    destino = _guess_destination(user_text)

    if destino == "math":
        resposta = math_responder(user_text)
        return "Professor de Matemática", resposta

    if destino == "history":
        resposta = history_responder(user_text)
        return "Professor de História", resposta

    resposta = base_responder(user_text)
    return "base", resposta