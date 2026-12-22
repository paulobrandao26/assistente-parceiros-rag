"""
ETAPA 2 DO RAG: buscar os trechos certos para a pergunta.

A busca tem 3 passos:
1. Semântica: acha trechos com o mesmo SENTIDO (mesmo com palavras diferentes).
2. Palavra-chave (BM25): acha trechos com as MESMAS PALAVRAS da pergunta.
   -> As duas listas são juntadas pelo RRF (fusão por posição).
3. Reranker: um segundo modelo lê "pergunta + trecho" juntos e dá a nota final.

Teste sozinho:
    python src/buscar.py
"""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# O formato do base.json é definido em preparar_base.py.
ARQUIVO_BASE = Path(__file__).parent.parent / "data" / "base.json"
PASTA_DOCUMENTOS = Path(__file__).parent.parent / "data" / "documents"

# Reranker multilíngue pequeno (cross-encoder).
MODELO_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

QUANTIDADE_CANDIDATOS = 15  # quantos trechos cada busca entrega para o reranker
QUANTIDADE_TRECHOS = 4      # quantos trechos vão para a IA ler

PALAVRAS_IGNORADAS = set(
    "a o as os um uma de do da dos das em no na nos nas por para com e ou "
    "que qual quais como quando onde se meu minha eu ao foi ser tem esta sao".split()
)


def separar_palavras(texto: str) -> list[str]:
    """Deixa em minúsculas, tira acentos e palavras comuns ('de', 'o', 'que'...)."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(letra for letra in texto if unicodedata.category(letra) != "Mn")
    palavras = re.findall(r"[a-z0-9]+", texto)
    return [p for p in palavras if p not in PALAVRAS_IGNORADAS and len(p) > 1]


def carregar_leve(classe, nome: str):
    """
    Carrega o modelo gastando menos memória (o servidor grátis só tem 2,7 GB).

    A tabela de palavras é a maior parte do modelo e só é consultada, então fica em
    meia precisão (bfloat16). As contas seguem em float32, que é mais rápido na CPU.
    """
    modelo = classe(nome, model_kwargs={"dtype": torch.bfloat16})
    for parte in modelo.modules():
        if isinstance(parte, torch.nn.Embedding) and parte.num_embeddings > 100_000:
            parte.register_forward_hook(lambda _parte, _entrada, saida: saida.float())
        elif not list(parte.children()):
            parte.float()
    return modelo


@lru_cache(maxsize=1)
def carregar_base() -> dict:
    """
    Carrega tudo uma vez só (lru_cache guarda o resultado).
    Da 2ª pergunta em diante, a busca é rápida.
    """
    if not ARQUIVO_BASE.exists():
        raise FileNotFoundError("Base não encontrada. Rode antes: python src/preparar_base.py")

    # Se algum .txt mudou depois da base, a busca usaria texto antigo. Avisa.
    data_base = ARQUIVO_BASE.stat().st_mtime
    if any(arquivo.stat().st_mtime > data_base for arquivo in PASTA_DOCUMENTOS.glob("*.txt")):
        print("AVISO: os documentos mudaram. Rode de novo: python src/preparar_base.py")

    base = json.loads(ARQUIVO_BASE.read_text(encoding="utf-8"))
    trechos = base["trechos"]
    if not trechos:
        raise ValueError("A base está vazia. Confira os .txt em data/documents.")

    return {
        "trechos": trechos,
        "modelo": carregar_leve(SentenceTransformer, base["modelo"]),
        "vetores": np.array([t["vetor"] for t in trechos]),
        "bm25": BM25Okapi([separar_palavras(t["texto"]) for t in trechos]),
        "reranker": carregar_leve(CrossEncoder, MODELO_RERANKER),
    }


def busca_semantica(pergunta: str) -> list[int]:
    """Passo 1: posições dos trechos, do mais parecido em SENTIDO para o menos."""
    base = carregar_base()
    vetor_pergunta = base["modelo"].encode("query: " + pergunta, normalize_embeddings=True)
    notas = base["vetores"] @ vetor_pergunta  # similaridade de cosseno (vetores com tamanho 1)
    return list(np.argsort(notas)[::-1])


def busca_palavra_chave(pergunta: str) -> list[int]:
    """
    Passo 2: posições dos trechos, do que mais tem as PALAVRAS da pergunta para o menos.

    BM25 dá mais peso para palavras raras ("CIP", "ERP") do que para
    palavras que aparecem em todo lugar ("repasse").
    """
    palavras = separar_palavras(pergunta)
    if not palavras:
        return []  # pergunta só com palavras comuns ("o que é?"): nada para comparar

    notas = carregar_base()["bm25"].get_scores(palavras)
    return list(np.argsort(notas)[::-1])


def juntar_por_posicao(*listas: list[int], k: int = 60) -> list[int]:
    """
    RRF (Reciprocal Rank Fusion): cada lista dá 1 / (k + posição) para o trecho.
    Quem aparece bem colocado nas duas listas soma mais e sobe.
    Usa só a POSIÇÃO, então não importa que as notas das buscas tenham escalas diferentes.
    """
    pontos = {}
    for lista in listas:
        for posicao, indice in enumerate(lista, start=1):
            pontos[indice] = pontos.get(indice, 0) + 1 / (k + posicao)
    return sorted(pontos, key=pontos.get, reverse=True)


def buscar(pergunta: str, quantidade: int = QUANTIDADE_TRECHOS) -> list[dict]:
    """Busca completa: semântica + palavra-chave -> RRF -> reranker."""
    base = carregar_base()
    trechos = base["trechos"]

    candidatos = juntar_por_posicao(
        busca_semantica(pergunta)[:QUANTIDADE_CANDIDATOS],
        busca_palavra_chave(pergunta)[:QUANTIDADE_CANDIDATOS],
    )[:QUANTIDADE_CANDIDATOS]

    # Passo 3: o reranker lê a pergunta e o trecho JUNTOS, por isso é mais preciso.
    # É mais lento, então só roda nos candidatos, não na base inteira.
    notas = base["reranker"].predict([(pergunta, trechos[i]["texto"]) for i in candidatos])
    ordem = np.argsort(notas)[::-1][:quantidade]

    return [
        {
            "secao": trechos[candidatos[j]]["secao"],
            "texto": trechos[candidatos[j]]["texto"],
            "fonte": trechos[candidatos[j]]["fonte"],
            "nota": float(notas[j]),
        }
        for j in ordem
    ]


if __name__ == "__main__":
    pergunta = input("Pergunta: ")
    for trecho in buscar(pergunta):
        print(f"\n[{trecho['nota']:.2f}] {trecho['secao']} — {trecho['fonte']}")
