"""Chatea con el bot en la terminal (sin WhatsApp). Muestra intencion y confianza.

Uso:  python -m scripts.chat_cli
"""
from app.model import Chatbot


def main():
    bot = Chatbot()
    print("Bot listo. Escribe 'salir' para terminar.\n")
    while True:
        try:
            text = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"salir", "exit", "quit"}:
            break
        p = bot.predict(text)
        print(f"Bot: {p.reply}")
        print(f"     [intencion={p.intent} | confianza={p.confidence:.2f}]\n")


if __name__ == "__main__":
    main()
