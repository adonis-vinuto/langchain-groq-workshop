from typing import List, Dict, Any
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AnyMessage
from langchain.tools import tool
from langchain_groq import ChatGroq

from .llm_factory import get_llm


MOCK_ALUNOS = {
    "2024001": {"nome": "Ana Souza", "serie": "6º B", "turno": "Manhã", "responsavel": "Marcos Souza"},
    "2024002": {"nome": "João Lima", "serie": "5º A", "turno": "Tarde", "responsavel": "Patrícia Lima"},
}


# --- Buscar aluno por matricula --- #
@tool
def buscar_aluno_por_matricula(matricula: str) -> Dict[str, Any]:
    """Busca dados do aluno pela matrícula.
    Args:
        matricula: Código de matrícula do aluno.
    """
    aluno = MOCK_ALUNOS.get(matricula)
    if not aluno:
        return {"ok": False, "msg": f"Aluno não encontrado para matrícula {matricula}."}
    return {"ok": True, "aluno": {"matricula": matricula, **aluno}}


# --- Emitir mock de declaracao de matricula --- #
@tool
def emitir_declaracao_matricula(nome_aluno: str, serie: str) -> str:
    """Gera mensagem de declaração de matrícula (mock).
    Args:
        nome_aluno: Nome completo do aluno
        serie: Série/Turma (ex.: '6º B')
    """
    return (
        f"Declaração: Confirmamos que {nome_aluno} está regularmente matriculado(a) na turma {serie}. "
        "Documento ficará disponível para retirada na secretaria em até 1 dia útil."
    )


# --- Mock da segunda via de boleto --- #
@tool
def gerar_segunda_via_boleto(matricula: str, mes: str = "atual") -> str:
    """Gera instruções/2ª via do boleto (mock).
    Args:
        matricula: Código de matrícula
        mes: Referência do boleto (ex.: 'outubro/2025' ou 'atual')
    """
    if matricula not in MOCK_ALUNOS:
        return f"Não foi possível localizar a matrícula {matricula}."

    return f"2ª via do boleto ({mes}) para matrícula {matricula}: encaminhada ao e-mail cadastrado do responsável."


# --- Consultar boletim --- #
@tool
def consultar_boletim(matricula: str) -> str:
    """Consulta boletim/notas (mock)."""
    if matricula not in MOCK_ALUNOS:
        return f"Matrícula {matricula} não encontrada."
    return (
        "Boletim parcial: Português 8.5, Matemática 8.0, História 9.0, Ciências 8.7. "
        "Boletim completo disponível no portal do responsável."
    )


# --- Configura as tools disponíveis no agente --- #
TOOLS = [buscar_aluno_por_matricula, emitir_declaracao_matricula, gerar_segunda_via_boleto, consultar_boletim]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

def get_llm_with_tools() -> ChatGroq:
    llm = get_llm(temperature=0) 
    return llm.bind_tools(TOOLS)


# ---  --- #
def llm_call(state: MessagesState):
    """O LLM decide se chama alguma tool ou se já responde.
    O SystemMessage define o papel e as diretrizes do agente.
    """
    llm_with_tools = get_llm_with_tools()

    system = SystemMessage(
        content=(
            "Você é um atendente da SECRETARIA ESCOLAR.\n"
            "Objetivo: ajudar o responsável/aluno usando as ferramentas disponíveis.\n"
            "Diretrizes:\n"
            "- Se o pedido exigir dados do sistema (aluno, boletim, boleto), chame a tool apropriada.\n"
            "- Se existirem mensagens de ferramenta (ToolMessage) acima, GERE UM RESUMO ÚTIL:\n"
            "  • o que você fez (quais ferramentas/ações),\n"
            "  • os dados principais obtidos (em bullet points),\n"
            "  • próximos passos (prazos, como retirar documento),\n"
            "  • e peça dados faltantes (nome completo, matrícula, série) se necessário.\n"
            "- Mantenha privacidade e não prometa além do possível.\n"
            "- Seja curto e direto como atendimento de secretaria, mas EVITE respostas genéricas como 'Atendimento concluído'.\n"
        )
    )

    ai_msg = llm_with_tools.invoke([system] + state["messages"])
    return {"messages": [ai_msg]}


# --- Nó para as ferramentas --- #
def tool_node(state: MessagesState):
    """Executa as tool calls emitidas pelo último AIMessage e retorna ToolMessages."""
    last = state["messages"][-1]
    results: List[AnyMessage] = []

    for call in getattr(last, "tool_calls", []) or []:
        tool_name = call["name"]
        args = call["args"]
        tool = TOOLS_BY_NAME.get(tool_name)
        if tool is None:
            results.append(ToolMessage(content=f"Tool '{tool_name}' não encontrada.", tool_call_id=call["id"]))
            continue
        try:
            observation = tool.invoke(args)
        except Exception as e:
            observation = f"Erro ao executar tool '{tool_name}': {e}"
        results.append(ToolMessage(content=str(observation), tool_call_id=call["id"]))

    return {"messages": results}

# --- Gera uma resposta final --- #
def finalize_node(state: MessagesState):
    """
    Gera uma resposta final útil baseada no histórico (incluindo ToolMessages).
    Não chama tools; só organiza e explica o que foi feito/dados encontrados.
    """
    from langchain_core.messages import AIMessage

    llm = get_llm(temperature=0)  # sem tools, só para redigir a saída final

    system = SystemMessage(
        content=(
            "Você é atendente da secretaria escolar. Monte a resposta final para o responsável, "
            "resumindo claramente o que foi feito com as ferramentas, os dados relevantes obtidos, "
            "próximos passos (prazos/retirada/envio), e peça dados faltantes se necessário. "
            "Se a conversa só pediu uma consulta (ex.: buscar aluno), apresente os dados encontrados em bullets. "
            "Não diga 'atendimento concluído' sem contexto. Seja objetivo e educado."
        )
    )

    # Passa todo o histórico (incluindo ToolMessages) para o LLM resumir direito
    msgs = state["messages"]
    ai = llm.invoke([system] + msgs)

    return {"messages": [ai]}


# --- Condicional --- #
def should_continue(state: MessagesState):
    """Se o LLM chamou tool(s), vá para o nó de tools; caso contrário, encerra (já respondeu)."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tool_node"
    return "finalize"


# --- Montagem do grafo --- #
def build_secretary_agent_graph():
    graph = StateGraph(MessagesState)

    graph.add_node("llm_call", llm_call)
    graph.add_node("tool_node", tool_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "llm_call")
    graph.add_conditional_edges("llm_call", should_continue, ["tool_node", "finalize"])
    graph.add_edge("tool_node", "llm_call")
    graph.add_edge("finalize", END)

    return graph.compile()


graph = build_secretary_agent_graph()