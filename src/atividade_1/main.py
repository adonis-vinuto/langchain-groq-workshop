from .agent import responder

def iniciar_chat():
    print("🎓 Bem-vindo ao Chat Escolar Virtual!")
    print("Digite 'sair' para encerrar.")
    print("-" * 50)

    while True:
        pergunta = input("Você: ")
        if pergunta.strip().lower() in ["sair", "exit", "quit"]:
            print("👋 Até logo!")
            break

        resposta = responder(pergunta)
        print(f"🤖 Atendente: {resposta}")
        print("-" * 50)

if __name__ == "__main__":
    iniciar_chat()
