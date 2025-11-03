
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage

from ...config import getenv
from ..tools.base_tools import ALL_BASE_TOOLS

llm = ChatGroq(
    api_key=getenv("GROQ_API_KEY"),
    model=getenv("GROQ_MODEL", "llama3-70b-8192"),
    temperature=0,
)

SYSTEM_PROMPT = """
Você é o atendente da SECRETARIA ESCOLAR.
Seu papel:
- Responder dúvidas gerais sobre a escola de forma educada e curta.
- Se o aluno só disser "oi" ou algo genérico, cumprimente e diga o que ele pode perguntar.
- Se a pergunta não for de alguma disciplina da escola, responda você mesmo.
- Se a pergunta for sobre alguma disciplina, mas que nao tem o agente para a mesma entao informe que nao tem professor para ela.
- Temos agentes especializados para as seguintes disciplinas: Matemática, História;
- Seja sempre educado.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{user_input}"),
])

base_agent = prompt | llm.bind_tools(ALL_BASE_TOOLS)

TOOLS_BY_NAME = {tool.name: tool for tool in ALL_BASE_TOOLS}

def responder(texto_usuario: str) -> str:
    """Recebe o texto do usuário, passa pelo agente e devolve a resposta."""
    
    result = base_agent.invoke({
        "user_input": texto_usuario,
    })

    if isinstance(result, AIMessage) and not result.tool_calls:
        return result.content

    if isinstance(result, AIMessage) and result.tool_calls:
        tool_call = result.tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {})

        tool = TOOLS_BY_NAME.get(tool_name)
        if not tool:
            return f"❌ Ferramenta '{tool_name}' não encontrada."

        print(f"🧩 Chamando tool: {tool_name}({tool_args})")
        tool_result = tool.invoke(tool_args)
        return tool_result

    return str(result)


def create_base_agent():
    return base_agent