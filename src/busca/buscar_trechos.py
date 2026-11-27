import json
import math
import re
import unicodedata
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer


RAIZ_PROJETO = Path(__file__).resolve().parents[2]
ARQUIVO_VETORES = RAIZ_PROJETO / "data" / "embeddings.json"

QUANTIDADE_RESULTADOS = 2
QUANTIDADE_CANDIDATOS = 10
FATOR_COMBINACAO = 60

# Valores iniciais para avaliação, não parâmetros definitivos.
PESO_SEMANTICO = 1.0
PESO_LEXICAL = 1.0
PESO_TITULO = 0.5


def normalizar_texto(texto: str) -> str:
    """Converte para minúsculas e remove acentos."""
    texto = unicodedata.normalize("NFD", texto.lower())

    return "".join(
        caractere
        for caractere in texto
        if unicodedata.category(caractere) != "Mn"
    )


PALAVRAS_IGNORADAS = {
    normalizar_texto(palavra)
    for palavra in (
        "a", "as", "o", "os", "um", "uma", "uns", "umas",
        "de", "do", "da", "dos", "das", "em", "no", "na",
        "nos", "nas", "por", "para", "com", "e", "ou",
        "que", "qual", "quais", "como", "quando", "onde",
        "é", "ser", "tem", "há", "ao", "aos", "se",
    )
}


@st.cache_resource
def carregar_modelo_embeddings(nome_modelo: str):
    """Mantém o modelo em memória entre as consultas."""
    return SentenceTransformer(nome_modelo)


def calcular_norma(vetor: list[float]) -> float:
    """Calcula o tamanho do vetor."""
    return math.sqrt(sum(numero * numero for numero in vetor))


def calcular_similaridade(
    vetor_a: list[float],
    vetor_b: list[float],
    norma_a: float | None = None,
    norma_b: float | None = None,
) -> float:
    """Calcula a similaridade de cosseno."""
    if len(vetor_a) != len(vetor_b):
        raise ValueError("Os vetores têm tamanhos diferentes.")

    if norma_a is None:
        norma_a = calcular_norma(vetor_a)

    if norma_b is None:
        norma_b = calcular_norma(vetor_b)

    if norma_a == 0 or norma_b == 0:
        return 0.0

    produto = sum(a * b for a, b in zip(vetor_a, vetor_b))
    similaridade = produto / (norma_a * norma_b)

    return max(-1.0, min(1.0, similaridade))


def extrair_palavras(texto: str) -> set[str]:
    """Extrai palavras normalizadas, removendo termos comuns."""
    palavras = re.findall(
        r"\b[a-z0-9]+\b",
        normalizar_texto(texto),
    )

    return {
        palavra
        for palavra in palavras
        if palavra not in PALAVRAS_IGNORADAS
    }


def calcular_correspondencia_titulo(
    palavras_pergunta: set[str],
    palavras_titulo: set[str],
) -> float:
    """
    Calcula o índice de Jaccard.

    Mede a proporção de palavras compartilhadas em relação
    ao conjunto total de palavras da pergunta e do título.
    """
    uniao = palavras_pergunta | palavras_titulo

    if not uniao:
        return 0.0

    return len(palavras_pergunta & palavras_titulo) / len(uniao)


@st.cache_data(max_entries=2)
def carregar_base(
    caminho: str,
    modificacao_ns: int,
    tamanho_bytes: int,
) -> dict:
    """
    Carrega e prepara a base.

    Data de modificação e tamanho fazem parte da chave do cache.
    """
    dados = json.loads(
        Path(caminho).read_text(encoding="utf-8")
    )

    if not isinstance(dados, dict):
        raise ValueError("O arquivo deve conter um objeto JSON.")

    nome_modelo = dados.get("model")
    trechos = dados.get("chunks", [])

    if not isinstance(nome_modelo, str) or not nome_modelo.strip():
        raise ValueError("O arquivo deve informar o modelo em 'model'.")

    if not isinstance(trechos, list):
        raise ValueError("O campo 'chunks' deve ser uma lista.")

    trechos_preparados = []
    dimensao = None

    for indice, trecho in enumerate(trechos):
        if not isinstance(trecho, dict):
            raise ValueError(f"O trecho {indice} deve ser um objeto.")

        texto = trecho.get("text")
        fonte = trecho.get("source")

        if not isinstance(texto, str) or not texto.strip():
            raise ValueError(f"O trecho {indice} não tem texto válido.")

        if not isinstance(fonte, str) or not fonte.strip():
            raise ValueError(f"O trecho {indice} não tem fonte válida.")

        embedding = trecho.get("embedding")

        if not isinstance(embedding, list) or not embedding:
            raise ValueError(
                f"O trecho {indice} não tem embedding válido."
            )

        if any(
            isinstance(valor, bool)
            or not isinstance(valor, (int, float))
            for valor in embedding
        ):
            raise ValueError(
                f"O embedding do trecho {indice} deve conter números."
            )

        vetor = [float(valor) for valor in embedding]

        if not all(math.isfinite(valor) for valor in vetor):
            raise ValueError(
                f"O embedding do trecho {indice} contém valores inválidos."
            )

        if dimensao is None:
            dimensao = len(vetor)
        elif len(vetor) != dimensao:
            raise ValueError(
                "Os embeddings da base têm dimensões diferentes."
            )

        metadados = trecho.get("metadata", {})

        if not isinstance(metadados, dict):
            raise ValueError(
                f"Os metadados do trecho {indice} devem ser um objeto."
            )

        secao = metadados.get("section", "")

        if not isinstance(secao, str):
            raise ValueError(
                f"A seção do trecho {indice} deve ser um texto."
            )

        trechos_preparados.append(
            {
                "id": trecho.get("id", str(indice)),
                "texto": texto,
                "fonte": fonte,
                "secao": secao,
                "metadados": metadados,
                "embedding": vetor,
                "norma": calcular_norma(vetor),
                "palavras": extrair_palavras(texto),
                "palavras_titulo": extrair_palavras(secao),
            }
        )

    return {
        "modelo": nome_modelo,
        "trechos": trechos_preparados,
    }


def buscar_trechos(
    pergunta: str,
    quantidade: int = QUANTIDADE_RESULTADOS,
) -> list[dict]:
    """Combina busca semântica, lexical e por título de seção."""
    if not isinstance(pergunta, str) or not pergunta.strip():
        raise ValueError("A pergunta não pode estar vazia.")

    if (
        isinstance(quantidade, bool)
        or not isinstance(quantidade, int)
        or quantidade < 1
    ):
        raise ValueError("A quantidade deve ser um inteiro maior que zero.")

    if not ARQUIVO_VETORES.is_file():
        raise FileNotFoundError(
            "Arquivo de vetores não encontrado. "
            "Execute: python src/preparacao/embed_documents.py"
        )

    informacoes = ARQUIVO_VETORES.stat()

    base = carregar_base(
        str(ARQUIVO_VETORES),
        informacoes.st_mtime_ns,
        informacoes.st_size,
    )

    if not base["trechos"]:
        return []

    modelo = carregar_modelo_embeddings(base["modelo"])

    vetor_pergunta = modelo.encode(
        pergunta.strip(),
        convert_to_numpy=True,
    ).tolist()

    norma_pergunta = calcular_norma(vetor_pergunta)
    palavras_pergunta = extrair_palavras(pergunta)
    resultados = []

    for indice, trecho in enumerate(base["trechos"]):
        similaridade = calcular_similaridade(
            vetor_pergunta,
            trecho["embedding"],
            norma_pergunta,
            trecho["norma"],
        )

        palavras_iguais = len(
            palavras_pergunta & trecho["palavras"]
        )

        correspondencia_titulo = calcular_correspondencia_titulo(
            palavras_pergunta,
            trecho["palavras_titulo"],
        )

        resultados.append(
            {
                "indice": indice,
                "id": trecho["id"],
                "pontuacao": similaridade,
                "palavras_iguais": palavras_iguais,
                "correspondencia_titulo": correspondencia_titulo,
                "secao": trecho["secao"],
                "texto": trecho["texto"],
                "fonte": trecho["fonte"],
                "metadados": trecho["metadados"],
            }
        )

    limite_candidatos = max(
        QUANTIDADE_CANDIDATOS,
        quantidade,
    )

    ranking_semantico = sorted(
        resultados,
        key=lambda item: item["pontuacao"],
        reverse=True,
    )[:limite_candidatos]

    ranking_lexical = sorted(
        (
            item
            for item in resultados
            if item["palavras_iguais"] > 0
        ),
        key=lambda item: (
            item["palavras_iguais"],
            item["pontuacao"],
        ),
        reverse=True,
    )[:limite_candidatos]

    ranking_titulo = sorted(
        (
            item
            for item in resultados
            if item["correspondencia_titulo"] > 0
        ),
        key=lambda item: (
            item["correspondencia_titulo"],
            item["pontuacao"],
        ),
        reverse=True,
    )[:limite_candidatos]

    pontuacoes_combinadas = {}

    rankings = (
        (ranking_semantico, PESO_SEMANTICO),
        (ranking_lexical, PESO_LEXICAL),
        (ranking_titulo, PESO_TITULO),
    )

    for ranking, peso in rankings:
        for posicao, item in enumerate(ranking, start=1):
            indice = item["indice"]

            pontuacoes_combinadas[indice] = (
                pontuacoes_combinadas.get(indice, 0.0)
                + peso / (FATOR_COMBINACAO + posicao)
            )

    candidatos = []

    for item in resultados:
        if item["indice"] not in pontuacoes_combinadas:
            continue

        item["pontuacao_hibrida"] = pontuacoes_combinadas[
            item["indice"]
        ]

        candidatos.append(item)

    candidatos.sort(
        key=lambda item: (
            item["pontuacao_hibrida"],
            item["pontuacao"],
        ),
        reverse=True,
    )

    selecionados = []
    vistos = set()

    for item in candidatos:
        # Remove apenas duplicatas exatas da mesma fonte.
        chave = (
            item["fonte"],
            " ".join(item["texto"].split()),
        )

        if chave in vistos:
            continue

        vistos.add(chave)

        selecionados.append(
            {
                chave_item: valor
                for chave_item, valor in item.items()
                if chave_item != "indice"
            }
        )

        if len(selecionados) >= quantidade:
            break

    return selecionados


def main() -> None:
    pergunta = input(
        "Digite sua pergunta sobre os documentos: "
    ).strip()

    if not pergunta:
        print("Você não digitou uma pergunta.")
        return

    print("Procurando por sentido, palavras e título da seção...")

    try:
        resultados = buscar_trechos(pergunta)
    except (OSError, ValueError, RuntimeError) as erro:
        print(f"Não foi possível realizar a busca: {erro}")
        return

    if not resultados:
        print("Nenhum trecho encontrado.")
        return

    print("\nTrechos mais relacionados:")

    for posicao, resultado in enumerate(resultados, start=1):
        print(f"\nTrecho {posicao}")
        print(f"Seção: {resultado['secao']}")
        print(f"Similaridade: {resultado['pontuacao']:.3f}")
        print(
            "Pontuação combinada: "
            f"{resultado['pontuacao_hibrida']:.4f}"
        )
        print(
            "Correspondência com o título: "
            f"{resultado['correspondencia_titulo']:.3f}"
        )
        print(
            "Palavras da pergunta encontradas: "
            f"{resultado['palavras_iguais']}"
        )
        print(f"Fonte: {resultado['fonte']}")
        print(resultado["texto"])

    print(
        "\nAtenção: as pontuações não representam "
        "probabilidade de acerto."
    )


if __name__ == "__main__":
    main()