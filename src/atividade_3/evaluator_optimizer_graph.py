from typing import TypedDict, List
from typing_extensions import Literal
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import HumanMessage, SystemMessage, AnyMessage
from langchain_groq import ChatGroq

from .llm_factory import get_llm


# --- Estrutura que guarda os dados do fluxo --- #
class SecretaryEvalOptState(MessagesState, total=False):
    input: str
    draft: str
    feedback: str
    verdict: Literal["ok", "revisar"]
    attempts: int
    output: str


# --- Estrutura da avaliação --- #
class Review(BaseModel):
    grade: Literal["ok", "revisar"] = Field(
        description="Responda 'ok' se o rascunho atende aos critérios; 'revisar' se precisar de melhorias."
    )
    feedback: str = Field(
        description=(
            "Se precisar revisar, dê orientações claras e específicas. "
            "Critérios: tom educado, clareza, objetividade, não prometer além do possível, "
            "privacidade (não pedir dados sensíveis desnecessários), e pedir dados que faltam."
        )
    )


# --- Extrair input do chat --- #
def extract_input_from_messages(state: SecretaryEvalOptState):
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

    return {"input": last_human.content, "attempts": 0}


# --- Gera um rascunho de resposta administrativa. Se houver feedback, incorpora --- #
def generator_node(state: SecretaryEvalOptState, llm: ChatGroq):
    user_text = state.get("input", "")
    feedback = state.get("feedback", "")

    sys = SystemMessage(
        content=(
            "Você é atendente da secretaria escolar. "
            "Escreva UMA resposta administrativa, cordial e objetiva, em português do Brasil. "
            "Se envolver financeiro, oriente sobre 2ª via/boletos sem expor dados sensíveis. "
            "Se envolver matrícula/histórico/boletim, explique próximos passos e prazos. "
            "Se faltarem dados, peça somente o essencial (ex.: nome completo do aluno, série/turma, turno). "
            "Mantenha privacidade e não prometa o que não está garantido."
        )
    )

    if feedback:
        human = HumanMessage(
            content=(
                f"Pedido do responsável: {user_text}\n"
                f"Melhore o rascunho anterior considerando este feedback objetivo: {feedback}"
            )
        )
    else:
        human = HumanMessage(content=f"Pedido do responsável: {user_text}")

    result = llm.invoke([sys, human])

    attempts = (state.get("attempts") or 0) + 1

    return {"draft": result.content, "attempts": attempts}


# --- Verifica se o rascunho atende aos critérios --- #
def evaluator_node(state: SecretaryEvalOptState, llm: ChatGroq):
    reviewer = llm.with_structured_output(Review)

    criteria = (
        "Avalie o rascunho de resposta da secretaria segundo: "
        "tom educado, clareza, objetividade, pedir apenas dados essenciais, "
        "não prometer além do possível, privacidade, e adequação ao pedido."
    )

    msg = reviewer.invoke(
        [
            SystemMessage(content=criteria),
            HumanMessage(content=f"Rascunho:\n\n{state.get('draft','')}"),
        ]
    )

    return {"verdict": msg.grade, "feedback": msg.feedback}


# --- Revisão final e envio ao chat --- #
def polish_node(state: SecretaryEvalOptState, llm: ChatGroq):
    draft = state.get("draft") or ""

    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Revise o texto abaixo para envio ao responsável: "
                    "mantenha o conteúdo, garanta saudação/despedida breves, corrija pontuação e leiaute. "
                    "Não adicione promessas novas."
                )
            ),
            HumanMessage(content=draft),
        ]
    )

    final_text = result.content
    messages = state.get("messages", []) + [HumanMessage(content=final_text)]

    return {"output": final_text, "messages": messages}


MAX_ATTEMPTS = 3  # evita loop infinito


# --- Roteamento --- #
def route_after_eval(state: SecretaryEvalOptState):
    """
    - Se o avaliador disser 'ok' → vai para polish (END depois).
    - Se disser 'revisar' mas já atingiu MAX_ATTEMPTS → segue para polish mesmo assim.
    - Se disser 'revisar' e ainda tem tentativa → volta para generator.
    """
    verdict = state.get("verdict")
    attempts = state.get("attempts", 0)

    if verdict == "ok":
        return "Accepted"
    if attempts >= MAX_ATTEMPTS:
        return "ForceAccept"
    return "Revise"


# --- Montagem do grafo --- #
def build_secretary_evalopt_graph(llm: ChatGroq):
    workflow = StateGraph(SecretaryEvalOptState)

    workflow.add_node("extract_input", extract_input_from_messages)
    workflow.add_node("generator", lambda s: generator_node(s, llm))
    workflow.add_node("evaluator", lambda s: evaluator_node(s, llm))
    workflow.add_node("polish", lambda s: polish_node(s, llm))

    workflow.add_edge(START, "extract_input")
    workflow.add_edge("extract_input", "generator")
    workflow.add_edge("generator", "evaluator")

    workflow.add_conditional_edges(
        "evaluator",
        route_after_eval,
        {
            "Accepted": "polish",
            "Revise": "generator",
            "ForceAccept": "polish",
        },
    )

    workflow.add_edge("polish", END)

    return workflow.compile()


graph = build_secretary_evalopt_graph(get_llm())