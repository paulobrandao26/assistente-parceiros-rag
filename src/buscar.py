"""
ETAPA 2 DO RAG: buscar os trechos mais parecidos com a pergunta.

Teste sozinho:
    python src/buscar.py
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ARQUIVO_BASE = Path(__file__).parent.parent / "data" / "base.json"

# Quantos trechos mandamos para a IA ler.
QUANTIDADE_TRECHOS = 4


@lru_cache(maxsize=1)
def carregar_base() -> tuple[SentenceTransformer, list[dict], np.ndarray]:
    """
    Carrega o modelo e a base uma vez só.

    lru_cache guarda o resultado: da 2ª pergunta em diante é instantâneo.
    """
    if not ARQUIVO_BASE.exists():
        raise FileNotFoundError("Base não encontrada. Rode antes: python src/preparar_base.py")

    base = json.loads(ARQUIVO_BASE.read_text(encoding="utf-8"))
    modelo = SentenceTransformer(base["modelo"])
    trechos = base["trechos"]

    # Matriz: uma linha por trecho, uma coluna por número do vetor.
    vetores = np.array([t["vetor"] for t in trechos])

    return modelo, trechos, vetores


def buscar(pergunta: str, quantidade: int = QUANTIDADE_TRECHOS) -> list[dict]:
    """Devolve os trechos mais parecidos, do mais para o menos parecido."""
    modelo, trechos, vetores = carregar_base()

    vetor_pergunta = modelo.encode("query: " + pergunta, normalize_embeddings=True)

    # Similaridade de cosseno de todos os trechos de uma vez.
    # Como os vetores têm tamanho 1, cosseno = produto escalar.
    notas = vetores @ vetor_pergunta

    # argsort ordena do menor para o maior; [::-1] inverte.
    melhores = np.argsort(notas)[::-1][:quantidade]

    return [
        {
            "secao": trechos[i]["secao"],
            "texto": trechos[i]["texto"],
            "fonte": trechos[i]["fonte"],
            "nota": float(notas[i]),
        }
        for i in melhores
    ]


if __name__ == "__main__":
    pergunta = input("Pergunta: ")
    for trecho in buscar(pergunta):
        print(f"\n[{trecho['nota']:.3f}] {trecho['secao']} — {trecho['fonte']}")
