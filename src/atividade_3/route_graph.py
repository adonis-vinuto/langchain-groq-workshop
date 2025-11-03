from typing import TypedDict, List
from typing_extensions import Literal
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, AnyMessage
from langchain_groq import ChatGroq

from .llm_factory import get_llm

# --- Estrutura que guarda os dados do fluxo --- #
class SecretaryState(MessagesState, total=False):
    input: str
    intent: str
    missing: bool
    missing_fields: List[str]
    draft: str
    output: str


# --- usado pelo nó de roteamento --- #
class IntentRoute(BaseModel):
    intent: Literal["matricula", "historico", "financeiro", "boletim", "outro"]
    missing: bool = Field(
        False, description="Se true, o atendente deve pedir dados antes de responder."
    )
    missing_fields: List[str] = Field(
        default_factory=list,
        description="Lista de dados que o responsável precisa informar, como nome_do_aluno, serie, turno",
    )


# --- Extrair input do chat --- #
def extract_input_from_messages(state: SecretaryState):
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


# --- Este nó lê o pedido do usuário e classifica qual é a intenção --- #
def detect_intent(state: SecretaryState, llm: ChatGroq):
    structured_llm = llm.with_structured_output(IntentRoute)

    result = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "Você trabalha na SECRETARIA de uma escola. "
                    "Sua tarefa é apenas CLASSIFICAR o pedido do responsável/aluno. "
                    "Opções de intenção:"
                    " - matricula: pedidos de matrícula, rematrícula, transferência"
                    " - historico: solicitação de histórico escolar, declaração, atestados"
                    " - financeiro: mensalidade, boleto, 2ª via, atraso, desconto"
                    " - boletim: pedido de boletim ou notas"
                    " - outro: qualquer coisa fora disso\n"
                    "Além disso, diga se falta algum dado para atender. "
                    "Por exemplo, quase sempre precisamos do NOME DO ALUNO e da SÉRIE/TURMA."
                )
            ),
            HumanMessage(content=state["input"]),
        ]
    )

    return {
        "intent": result.intent,
        "missing": result.missing,
        "missing_fields": result.missing_fields,
    }


# --- Solicitar informações --- #
def ask_for_missing(state: SecretaryState, llm: ChatGroq):
    missing_fields = state.get("missing_fields") or []
    intent = state.get("intent") or "outro"

    human_text = (
        f"Faltam estes dados para concluir o atendimento de '{intent}': {', '.join(missing_fields)}. "
        "Peça esses dados de forma educada e direta."
    )

    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Você é atendente da secretaria escolar. "
                    "Peça os dados que estão faltando em UMA mensagem curta, educada e clara. "
                    "Comece com 'Certo!' ou 'Perfeito!'."
                )
            ),
            HumanMessage(content=human_text),
        ]
    )

    return {
        "draft": result.content,
    }


# --- Criar retorno --- #
def draft_secretary_reply(state: SecretaryState, llm: ChatGroq):
    intent = state.get("intent") or "outro"
    user_text = state.get("input") or ""

    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Você é um atendente da secretaria escolar. "
                    "Escreva uma resposta administrativa, cordial e objetiva, baseada na intenção informada. "
                    "Se for financeiro: informe sobre boleto/mensalidade. "
                    "Se for matrícula: peça documentação ou informe próximo passo. "
                    "Se for histórico: informe prazo e se há taxa. "
                    "Se for boletim: informe como acessar ou quando estará disponível."
                )
            ),
            HumanMessage(
                content=f"Intenção: {intent}. Mensagem original do responsável: {user_text}"
            ),
        ]
    )

    return {
        "draft": result.content,
    }


# --- Melhorar retorno --- #
def polish_reply(state: SecretaryState, llm: ChatGroq):
    draft = state.get("draft") or ""

    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Você é assistente da secretaria escolar e vai REVISAR o texto abaixo. "
                    "Deixe-o bem educado, com saudação e despedida curtas, português do Brasil, "
                    "sem prometer o que não está no texto, e mantendo as informações."
                )
            ),
            HumanMessage(content=draft),
        ]
    )

    final_text = result.content
    updated_messages = state.get("messages", []) + [AIMessage(content=final_text)]

    return {
        "output": final_text,
        "messages": updated_messages,
    }


# --- Roteamento --- #
def route_after_detect(state: SecretaryState):
    if state.get("missing"):
        return "ask_for_missing"
    else:
        return "draft_secretary_reply"


# --- Montagem do grafo --- #
def build_route_graph(llm: ChatGroq):
    workflow = StateGraph(SecretaryState)

    workflow.add_node("extract_input", extract_input_from_messages)

    workflow.add_node("detect_intent", lambda s: detect_intent(s, llm))
    workflow.add_node("ask_for_missing", lambda s: ask_for_missing(s, llm))
    workflow.add_node("draft_secretary_reply", lambda s: draft_secretary_reply(s, llm))
    workflow.add_node("polish_reply", lambda s: polish_reply(s, llm))

    workflow.add_edge(START, "extract_input")
    workflow.add_edge("extract_input", "detect_intent")

    workflow.add_conditional_edges(
        "detect_intent",
        route_after_detect,
        {
            "ask_for_missing": "ask_for_missing",
            "draft_secretary_reply": "draft_secretary_reply",
        },
    )

    workflow.add_edge("ask_for_missing", "polish_reply")

    workflow.add_edge("draft_secretary_reply", "polish_reply")

    workflow.add_edge("polish_reply", END)

    return workflow.compile()


graph = build_route_graph(get_llm())