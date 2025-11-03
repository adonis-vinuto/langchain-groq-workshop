from typing import TypedDict, List, Annotated
import operator

from typing_extensions import Literal
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.types import Send
from langchain_core.messages import HumanMessage, SystemMessage, AnyMessage
from langchain_groq import ChatGroq

from .llm_factory import get_llm


# --- Estrutura das tarefas --- #
class SubTask(BaseModel):
    name: str = Field(
        description="Nome curto da subtarefa de secretaria, ex.: 'emitir declaração', 'gerar 2a via de boleto'."
    )
    description: str = Field(
        description="Descrição do que precisa ser feito para atender a subtarefa."
    )


# ---  --- #
class SubTasks(BaseModel):
    subtasks: List[SubTask] = Field(
        description="Lista de subtarefas de secretaria escolar que precisam ser executadas."
    )


# --- Estrutura que guarda os dados do fluxo do orquestrador, global --- #
class SecretaryOrchState(MessagesState, total=False):
    input: str
    subtasks: List[SubTask]
    completed_subtasks: Annotated[List[str], operator.add]
    output: str


# --- Estrutura que guarda os dados do fluxo do worker --- #
class WorkerState(TypedDict):
    subtask: SubTask
    completed_subtasks: Annotated[List[str], operator.add]


# --- Extrair input do chat --- #
def extract_input_from_messages(state: SecretaryOrchState):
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


# --- orchestrator, lê o pedido do responsável e planeja subtarefas de secretaria --- #
def orchestrator_node(state: SecretaryOrchState, llm: ChatGroq):
    """
    Ex.: "preciso de declaração e segunda via do boleto"
    -> planeja 2 subtarefas:
       1. Gerar declaração de matrícula
       2. Emitir 2ª via de boleto
    """
    planner = llm.with_structured_output(SubTasks)

    user_text = state["input"]

    result = planner.invoke(
        [
            SystemMessage(
                content=(
                    "Você é coordenador da SECRETARIA ESCOLAR. "
                    "Leia o pedido e QUEBRE em subtarefas independentes de secretaria. "
                    "Exemplos de subtarefas: emitir declaração, informar documentos para matrícula, "
                    "gerar 2ª via de boleto, atualizar dados do aluno, informar status de histórico, etc. "
                    "Só crie subtarefas que façam sentido para secretaria."
                )
            ),
            HumanMessage(content=user_text),
        ]
    )

    return {"subtasks": result.subtasks}


# --- worker, recebe uma das subtarefas --- #
def worker_secretary_node(state: WorkerState, llm: ChatGroq):
    subtask = state["subtask"]

    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Você é atendente da secretaria escolar. "
                    "Escreva uma resposta curta, educada e objetiva para a subtarefa informada. "
                    "Se for algo que depende de documento, diga quais documentos. "
                    "Se envolver financeiro, peça nome completo do aluno e período. "
                    "Não cumprimente demais, seja direto."
                )
            ),
            HumanMessage(
                content=f"Subtarefa: {subtask.name}\nDescrição: {subtask.description}"
            ),
        ]
    )

    return {
        "completed_subtasks": [f"• {result.content}"]
    }


# --- Junta tudo --- #
def synthesizer_node(state: SecretaryOrchState):
    completed = state.get("completed_subtasks") or []

    final_text = "📚 Atendimento da Secretaria (tarefas executadas):\n\n" + "\n".join(
        completed
    )

    messages = state.get("messages", []) + [HumanMessage(content=final_text)]

    return {
        "output": final_text,
        "messages": messages,
    }


# --- Cria os workers dinamicamente --- #
def assign_workers(state: SecretaryOrchState):
    """
    Para cada subtarefa planejada, cria um worker.
    """
    sends = []
    for st in state.get("subtasks", []):
        sends.append(
            Send(
                "worker_secretary",
                {"subtask": st},
            )
        )
    return sends


# --- Montagem do grafo --- #
def build_secretary_orchestrator_graph(llm: ChatGroq):
    workflow = StateGraph(SecretaryOrchState)

    workflow.add_node("extract_input", extract_input_from_messages)
    workflow.add_node("orchestrator", lambda s: orchestrator_node(s, llm))
    workflow.add_node("worker_secretary", lambda s: worker_secretary_node(s, llm))
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.add_edge(START, "extract_input")
    workflow.add_edge("extract_input", "orchestrator")

    workflow.add_conditional_edges(
        "orchestrator",
        assign_workers,
        ["worker_secretary"],
    )

    workflow.add_edge("worker_secretary", "synthesizer")

    workflow.add_edge("synthesizer", END)

    return workflow.compile()


graph = build_secretary_orchestrator_graph(get_llm())