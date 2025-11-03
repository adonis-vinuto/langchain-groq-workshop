from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage

from ...config import getenv
from ..tools.math_tools import ALL_MATH_TOOLS

llm = ChatGroq(
    api_key=getenv("GROQ_API_KEY"),
    model=getenv("GROQ_MODEL", "llama3-70b-8192"),
    temperature=0,
)

SYSTEM_PROMPT = """
Você é o PROFESSOR DE MATEMÁTICA da escola.
Seu papel:
- Ajudar o aluno com contas simples.
- Explicar de forma clara e curta.
- Sempre que o aluno pedir para somar dois números, use a ferramenta `somar_numeros`.
- Se o aluno pedir algo fora da matemática, diga que ele pode falar com a secretaria.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{user_input}"),
])

math_agent = prompt | llm.bind_tools(ALL_MATH_TOOLS)

TOOLS_BY_NAME = {tool.name: tool for tool in ALL_MATH_TOOLS}


def responder(texto_usuario: str) -> str:
    """Recebe o texto do usuário, passa pelo agente e devolve a resposta."""

    result = math_agent.invoke({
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


def create_math_agent():
    return math_agent