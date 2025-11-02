from typing import Annotated
from langchain_core.tools import tool

ALUNOS_FAKE_DB = {
    "2024001": {
        "nome": "Ana Souza",
        "turma": "6º Ano B",
        "status": "Ativo",
        "responsavel": "Marcos Souza",
    },
    "2024002": {
        "nome": "Bruno Lima",
        "turma": "7º Ano A",
        "status": "Ativo",
        "responsavel": "Carla Lima",
    },
    "2024003": {
        "nome": "Carla Mendes",
        "turma": "8º Ano C",
        "status": "Inadimplente",
        "responsavel": "João Mendes",
    },
}

@tool("buscar_aluno_por_matricula")
def buscar_aluno_por_matricula(
    matricula: Annotated[str, "Matrícula do aluno, por exemplo '2024001'"]
) -> str:
    """Retorna os dados do aluno com base na matrícula informada."""

    aluno = ALUNOS_FAKE_DB.get(matricula)
    if not aluno:
        return f"Não encontrei aluno com a matrícula {matricula}."
    return (
        f"Dados do aluno {matricula}:\n"
        f"- Nome: {aluno['nome']}\n"
        f"- Turma: {aluno['turma']}\n"
        f"- Status: {aluno['status']}\n"
        f"- Responsável: {aluno['responsavel']}"
    )

ALL_SECRETARIA_TOOLS = [buscar_aluno_por_matricula]