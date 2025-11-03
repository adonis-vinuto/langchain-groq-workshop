from .router import handle_user_message

def run_chat() -> None:
    print("🎓 Bem-vindo ao Sistema Escolar (Atividade 2)!")
    print("Modo: router completo (decide + responde)")
    print("Digite 'sair' para encerrar.")
    print("--------------------------------------------------")

    while True:
        texto_usuario = input("Você: ").strip()
        if texto_usuario.lower() in ("sair", "exit", "quit"):
            print("👋 Até mais!")
            break

        agente, resposta = handle_user_message(texto_usuario)

        print(f"🤖 {agente}: {resposta}")
        print("--------------------------------------------------")

if __name__ == "__main__":
    run_chat()