from typing import TypedDict, List
from typing_extensions import Literal
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import HumanMessage, SystemMessage, AnyMessage
from langchain_groq import ChatGroq

from .llm_factory import get_llm

# --- Estrutura que guarda os dados do fluxo --- #
class SecretaryParallelState(MessagesState, total=False):
    input: str
    intent_summary: str
    short_reply: str
    missing_checklist: str
    output: str


# --- Extrair input do chat --- #
def extract_input_from_messages(state: SecretaryParallelState):
    if state.get("input"):
        return {}

    messages: List[AnyMessage] = state.get("messages", [])

    last_human = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_human = msg
            break

    if not last_human:
        return {}

    return {"input": last_human.content}


# --- Constrói um resumo da intenção --- #
def build_intent_summary(state: SecretaryParallelState, llm: ChatGroq):
    user_text = state.get("input", "")

    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Você é atendente da SECRETARIA escolar e deve resumir o pedido do responsável "
                    "em UMA frase, identificando o assunto principal (matrícula, boleto, histórico, boletim, outro). "
                    "Se não der pra saber, diga que não está claro."
                )
            ),
            HumanMessage(content=user_text),
        ]
    )

    return {"intent_summary": result.content}


# --- Constrói uma resposta curta --- #
def build_short_reply(state: SecretaryParallelState, llm: ChatGroq):
    user_text = state.get("input", "")

    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Você é atendente da secretaria escolar. "
                    "Responda de forma curta, educada e direta, como se fosse pelo WhatsApp da escola. "
                    "Se o pedido for vago, diga que precisa de mais detalhes."
                )
            ),
            HumanMessage(content=user_text),
        ]
    )

    return {"short_reply": result.content}


# --- Constrói um checklist de dados que podem faltar --- #
def build_missing_checklist(state: SecretaryParallelState, llm: ChatGroq):
    user_text = state.get("input", "")

    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Você é atendente da secretaria escolar. "
                    "Com base no pedido abaixo, monte uma lista de DADOS que normalmente pedimos "
                    "(ex: nome completo do aluno, série/turma, turno, nome do responsável, CPF para financeiro, etc.). "
                    "Se já parecer completo, diga apenas: 'Parece completo, posso seguir com o atendimento.'"
                )
            ),
            HumanMessage(content=user_text),
        ]
    )

    return {"missing_checklist": result.content}


# --- Agregador usando os outros nós e retorna a mensagem --- #
def aggregate_secretary_outputs(state: SecretaryParallelState):
    intent_summary = state.get("intent_summary") or "Não consegui identificar claramente o assunto."
    short_reply = state.get("short_reply") or "Certo! Pode me informar mais detalhes, por favor?"
    missing_checklist = state.get("missing_checklist") or "Sem checklist."

    final_text = (
        "📚 *Atendimento da Secretaria Escolar*\n\n"
        f"🟣 Entendi que o assunto é: {intent_summary}\n\n"
        f"🟢 Resposta sugerida ao responsável:\n{short_reply}\n\n"
        f"📝 Dados que posso pedir se faltar algo:\n{missing_checklist}"
    )

    messages = state.get("messages", []) + [HumanMessage(content=final_text)]

    return {
        "output": final_text,
        "messages": messages,
    }


# --- Montagem do grafo --- #
def build_secretary_parallel_graph(llm: ChatGroq):
    workflow = StateGraph(SecretaryParallelState)

    workflow.add_node("extract_input", extract_input_from_messages)

    workflow.add_node("intent_summary", lambda s: build_intent_summary(s, llm))
    workflow.add_node("short_reply", lambda s: build_short_reply(s, llm))
    workflow.add_node("missing_checklist", lambda s: build_missing_checklist(s, llm))

    workflow.add_node("aggregate", aggregate_secretary_outputs)

    workflow.add_edge(START, "extract_input")

    workflow.add_edge("extract_input", "intent_summary")
    workflow.add_edge("extract_input", "short_reply")
    workflow.add_edge("extract_input", "missing_checklist")

    workflow.add_edge("intent_summary", "aggregate")
    workflow.add_edge("short_reply", "aggregate")
    workflow.add_edge("missing_checklist", "aggregate")

    workflow.add_edge("aggregate", END)

    return workflow.compile()

graph = build_secretary_parallel_graph(get_llm())