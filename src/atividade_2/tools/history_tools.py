from typing import Annotated
from langchain_core.tools import tool

@tool("buscar_evento_historico")
def buscar_evento_historico(
    evento: Annotated[
        str,
        (
            "Nome do evento histórico. "
            "Deve ser um dos seguintes: "
            "'Independência do Brasil', 'Proclamação da República' ou 'Descobrimento do Brasil'. "
            "Se for outro evento, responda com 'Evento não encontrado'."
        )
    ],
) -> str:
    """
    Retorna uma breve descrição de um dos principais eventos históricos.
    Se o evento não estiver entre os reconhecidos, retorna uma mensagem padrão.
    """
    evento_normalizado = evento.lower()

    eventos = {
        "independência do brasil": "A Independência do Brasil foi em 7 de setembro de 1822.",
        "proclamação da república": "A Proclamação da República foi em 15 de novembro de 1889.",
        "descobrimento do brasil": "O Brasil foi descoberto em 22 de abril de 1500.",
    }

    for chave, valor in eventos.items():
        if chave in evento_normalizado:
            return valor

    return "Evento não encontrado. Tente perguntar sobre 'Independência', 'Proclamação' ou 'Descobrimento'."

ALL_HISTORY_TOOLS = [buscar_evento_historico]