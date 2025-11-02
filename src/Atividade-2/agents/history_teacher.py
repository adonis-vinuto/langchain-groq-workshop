from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage

from ...config import getenv
from ..tools.history_tools import ALL_HISTORY_TOOLS

llm = ChatGroq(
    api_key=getenv("GROQ_API_KEY"),
    model=getenv("GROQ_MODEL", "llama3-70b-8192"),
    temperature=0,
)

SYSTEM_PROMPT = """
Você é o PROFESSOR DE HISTÓRIA da escola.
Seu papel:
- Responder perguntas sobre eventos históricos.
- Ser didático, mas curto.
- Sempre que o aluno perguntar sobre um evento (ex: 'independência', 'proclamação'), use a ferramenta `buscar_evento_historico`.
- Se o aluno perguntar algo que não é de história, diga que ele pode perguntar para outro professor ou para a secretaria.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{user_input}"),
])

history_agent = prompt | llm.bind_tools(ALL_HISTORY_TOOLS)

TOOLS_BY_NAME = {tool.name: tool for tool in ALL_HISTORY_TOOLS}

def responder(texto_usuario: str) -> str:
    """Recebe o texto do usuário, passa pelo agente e devolve a resposta."""
    
    result = history_agent.invoke({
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


def create_history_agent():
    return history_agent