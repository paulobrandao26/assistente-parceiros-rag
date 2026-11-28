"""
ETAPA 1 DO RAG: preparar a base de conhecimento.

Roda uma vez (ou sempre que os documentos mudarem):
    python src/preparar_base.py

O que faz:
1. Lê cada .txt de data/documents (a 1ª linha é o link da fonte).
2. Divide o texto em trechos: um trecho por seção (título em MAIÚSCULAS).
3. Transforma cada trecho em um vetor (embedding).
4. Salva tudo em data/base.json.
"""

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

PASTA_DOCUMENTOS = Path(__file__).parent.parent / "data" / "documents"
ARQUIVO_BASE = Path(__file__).parent.parent / "data" / "base.json"

# Modelo de embeddings multilíngue (entende português).
# Os modelos "e5" pedem um prefixo: "passage: " no texto e "query: " na pergunta.
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-base"

# Seções que não ajudam a responder perguntas.
SECOES_IGNORADAS = {"ESCOPO DA FONTE", "LIMITES DA CONSULTA"}


def eh_titulo(linha: str) -> bool:
    """
    Um título é uma linha curta, toda em maiúsculas, que começa com letra
    e tem pelo menos 3 letras (assim "R$ 150,00" não vira título).
    """
    linha = linha.strip()
    letras = sum(1 for letra in linha if letra.isalpha())
    return (
        len(linha) <= 100
        and letras >= 3
        and linha[0].isalpha()
        and linha.isupper()
    )


def dividir_em_secoes(texto: str) -> list[dict]:
    """
    Divide o documento em seções.

    Cada seção vira um trecho com: título + conteúdo.
    Juntar o título ao conteúdo ajuda a busca (o título resume o assunto).
    """
    secoes = []
    titulo = None  # o texto antes do 1º título (cabeçalho com "Título:" e datas) fica de fora
    linhas = []

    for linha in texto.splitlines():
        if eh_titulo(linha):
            # Achou um título novo: fecha a seção anterior.
            if titulo and titulo not in SECOES_IGNORADAS:
                conteudo = "\n".join(linhas).strip()
                if conteudo:
                    secoes.append({"secao": titulo, "texto": f"{titulo}\n{conteudo}"})
            titulo = linha.strip()
            linhas = []
        else:
            linhas.append(linha)

    # Fecha a última seção do arquivo.
    if titulo and titulo not in SECOES_IGNORADAS:
        conteudo = "\n".join(linhas).strip()
        if conteudo:
            secoes.append({"secao": titulo, "texto": f"{titulo}\n{conteudo}"})

    return secoes


def ler_documentos() -> list[dict]:
    """Lê todos os .txt e devolve a lista de trechos com a fonte."""
    trechos = []

    for arquivo in sorted(PASTA_DOCUMENTOS.glob("*.txt")):
        linhas = arquivo.read_text(encoding="utf-8-sig").strip().splitlines()
        if not linhas:
            print(f"{arquivo.name}: arquivo vazio, pulei.")
            continue

        fonte = linhas[0].strip()          # 1ª linha: link da fonte
        texto = "\n".join(linhas[1:])      # resto: o conteúdo

        if not fonte.startswith("https://"):
            raise ValueError(f"{arquivo.name}: a 1ª linha deve ser o link https:// da fonte.")

        secoes = dividir_em_secoes(texto)
        for secao in secoes:
            secao["fonte"] = fonte
        trechos.extend(secoes)

        print(f"{arquivo.name}: {len(secoes)} trechos")

    return trechos


def main() -> None:
    trechos = ler_documentos()

    print("Carregando o modelo de embeddings...")
    modelo = SentenceTransformer(MODELO_EMBEDDINGS)

    # normalize_embeddings=True deixa todo vetor com tamanho 1.
    # Assim a similaridade de cosseno vira um simples produto escalar.
    vetores = modelo.encode(
        ["passage: " + t["texto"] for t in trechos],
        normalize_embeddings=True,
    )

    for trecho, vetor in zip(trechos, vetores):
        trecho["vetor"] = vetor.tolist()

    base = {"modelo": MODELO_EMBEDDINGS, "trechos": trechos}
    ARQUIVO_BASE.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")

    print(f"Base salva em {ARQUIVO_BASE} com {len(trechos)} trechos.")


if __name__ == "__main__":
    main()
