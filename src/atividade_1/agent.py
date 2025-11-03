from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage
from ..config import getenv

from .tools import ALL_SECRETARIA_TOOLS 

llm = ChatGroq(
    api_key=getenv("GROQ_API_KEY"),
    model=getenv("GROQ_MODEL", "llama3-70b-8192"),
    temperature=0,
)

SYSTEM_PROMPT = """
Você é o atendente da SECRETARIA ESCOLAR.
Seu papel:
- Responder dúvidas gerais sobre a escola de forma educada e curta.
- Se o usuário informar uma matrícula ou pedir dados de um aluno, use a ferramenta apropriada.
- Se a matrícula não existir, avise de forma educada.
- Se o usuário não der matrícula, peça de forma educada.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{user_input}"),
])


secretaria_agent = prompt | llm.bind_tools(ALL_SECRETARIA_TOOLS)

TOOLS_BY_NAME = {tool.name: tool for tool in ALL_SECRETARIA_TOOLS}

def responder(texto_usuario: str) -> str:
    """Recebe o texto do usuário, passa pelo agente e devolve a resposta."""
    
    result = secretaria_agent.invoke({
        "user_input": texto_usuario,
    })

    # --- Se for resposta direta --- #
    if isinstance(result, AIMessage) and not result.tool_calls:
        return result.content

    # --- Se o agente pediu uma tool --- #
    if isinstance(result, AIMessage) and result.tool_calls:
        tool_call = result.tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {})

        tool = TOOLS_BY_NAME.get(tool_name)
        if not tool:
            resposta = f"❌ Ferramenta '{tool_name}' não encontrada."
        else:
            print(f"🧩 Chamando tool: {tool_name}({tool_args})")
            resposta = tool.invoke(tool_args)

        return resposta

    return str(result)
