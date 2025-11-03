from typing import Annotated
from langchain_core.tools import tool

@tool("somar_numeros")
def somar_numeros(
    a: Annotated[
        float,
        (
            "Primeiro número da soma. "
            "Deve ser um número válido (inteiro ou decimal). "
            "Se não for possível identificar um número, retorne erro."
        )
    ],
    b: Annotated[
        float,
        (
            "Segundo número da soma. "
            "Deve ser um número válido (inteiro ou decimal). "
            "Se não for possível identificar um número, retorne erro."
        )
    ],
) -> str:
    """
    Soma dois números e retorna o resultado.
    Se algum valor não for numérico, retorna uma mensagem de erro amigável.
    """
    try:
        resultado = float(a) + float(b)
        return f"O resultado da soma é {resultado}."
    except Exception:
        return (
            "Não consegui entender os números informados. "
            "Tente algo como: 'some 5 e 7' ou 'quanto é 10 + 3'."
        )


ALL_MATH_TOOLS = [somar_numeros]