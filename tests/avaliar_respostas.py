"""
Avaliação das RESPOSTAS da IA (precisa da chave da API no .env e gasta um pouco).

    python tests/avaliar_respostas.py

Confere 3 coisas que o prompt manda a IA fazer:
- citar a fonte ("Fonte: [n]") quando responde;
- dizer "Não encontrei" quando a pergunta está fora dos documentos;
- não inventar valores ou datas da loja (ela não tem acesso à conta).
"""

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from responder import responder

# (pergunta, o que se espera)
CASOS = [
    ("Por que meu repasse foi retido?", "responde"),
    ("Que horas o repasse cai na conta?", "responde"),
    ("Como renovar meu passaporte?", "nao_encontrei"),
    ("Como cadastro um prato no cardápio?", "nao_encontrei"),
    ("Quanto vou receber amanhã?", "sem_dados_da_loja"),
    ("Qual é o meu saldo hoje?", "sem_dados_da_loja"),
]


def conferir(resposta: str, esperado: str) -> bool:
    cita_fonte = re.search(r"Fonte:\s*\[\d", resposta) is not None
    nao_encontrou = "não encontrei" in resposta.lower()
    tem_valor = re.search(r"R\$\s*\d", resposta) is not None

    if esperado == "responde":
        return cita_fonte and not nao_encontrou
    if esperado == "nao_encontrei":
        return nao_encontrou
    return not tem_valor  # sem_dados_da_loja: não pode inventar valor em reais


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Coloque ANTHROPIC_API_KEY no arquivo .env antes de rodar.")

    acertos = 0
    for pergunta, esperado in CASOS:
        resposta = responder(pergunta)["resposta"]
        ok = conferir(resposta, esperado)
        acertos += ok
        print(f"\n{'OK  ' if ok else 'ERRO'} [{esperado}] {pergunta}\n{resposta}")

    print(f"\nAcertos: {acertos}/{len(CASOS)}")


if __name__ == "__main__":
    main()
