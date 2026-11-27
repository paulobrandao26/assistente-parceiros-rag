import json
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer

from chunk_documents import extrair_url, separar_secoes


RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DATA_DIR = RAIZ_PROJETO / "data" / "documents"
OUTPUT_FILE = RAIZ_PROJETO / "data" / "embeddings.json"

MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def extrair_metadados(texto: str) -> dict:
    """Extrai informações do cabeçalho, sem indexá-lo isoladamente."""
    campos = {
        "Título": "title",
        "Autor indicado na página": "author",
        "Publicação indicada": "published",
        "Publicação indicada na página": "published",
        "Atualização indicada": "updated",
        "Atualização indicada na página": "updated",
        "Fonte consultada em": "consulted",
    }

    metadados = {}

    for linha in texto.splitlines():
        chave, separador, valor = linha.partition(":")

        if separador and chave.strip() in campos:
            metadados[campos[chave.strip()]] = valor.strip()

    return metadados


def contar_tokens(model, texto: str) -> int:
    """Conta tokens incluindo os marcadores especiais do modelo."""
    return len(
        model.tokenizer(
            texto,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )["input_ids"]
    )


def dividir_por_tokens(
    model,
    corpo: str,
    prefixo: str,
) -> list[str]:
    """
    Divide o corpo respeitando o limite real do modelo.

    Repete o título e a identificação da fonte em cada parte.
    Não descarta o restante do texto.
    """
    limite = model.max_seq_length

    if contar_tokens(model, prefixo) >= limite:
        raise ValueError(
            "O título e a identificação da fonte são longos demais."
        )

    restante = corpo.strip()
    partes = []

    while restante:
        if contar_tokens(model, prefixo + restante) <= limite:
            partes.append(prefixo + restante)
            break

        # Localiza um corte que caiba no limite de tokens.
        inicio = 1
        fim = len(restante)
        melhor_corte = 0

        while inicio <= fim:
            meio = (inicio + fim) // 2
            candidato = prefixo + restante[:meio]

            if contar_tokens(model, candidato) <= limite:
                melhor_corte = meio
                inicio = meio + 1
            else:
                fim = meio - 1

        if melhor_corte == 0:
            raise ValueError(
                "Não foi possível encaixar o conteúdo no limite do modelo."
            )

        # Prefere parágrafo, frase ou espaço para evitar cortar palavras.
        minimo = melhor_corte // 2
        corte = melhor_corte

        for padrao in (r"\n\s*\n", r"[.!?](?=\s)", r"\s+"):
            fronteiras = [
                correspondencia.end()
                for correspondencia in re.finditer(
                    padrao,
                    restante[:melhor_corte],
                )
                if correspondencia.end() >= minimo
            ]

            if fronteiras:
                corte = fronteiras[-1]
                break

        parte = restante[:corte].strip()

        # Validação final: nenhum trecho é salvo acima do limite.
        while parte and contar_tokens(model, prefixo + parte) > limite:
            corte -= 1
            parte = restante[:corte].strip()

        if not parte:
            raise ValueError(
                "Não foi possível dividir o texto com segurança."
            )

        partes.append(prefixo + parte)
        restante = restante[corte:].lstrip()

    return partes


def load_chunks(model) -> list[dict]:
    """Cria trechos por seção, respeitando o limite em tokens."""
    records = []

    for file_path in sorted(DATA_DIR.glob("*.txt")):
        texto = file_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not texto:
            print(f"Ignorando arquivo vazio: {file_path.name}")
            continue

        linhas = texto.splitlines()
        source_url = extrair_url(linhas[0])

        document_text = "\n".join(linhas[1:]).strip()
        secoes = separar_secoes(document_text)

        cabecalho = "\n\n".join(
            corpo for titulo, corpo in secoes if not titulo
        )

        metadados = extrair_metadados(cabecalho)

        if not metadados.get("title"):
            raise ValueError(
                f"{file_path.name}: falta 'Título:' no cabeçalho."
            )

        secoes_conteudo = [
            (titulo, corpo)
            for titulo, corpo in secoes
            if titulo
        ]

        if not secoes_conteudo:
            raise ValueError(
                f"{file_path.name}: nenhuma seção encontrada."
            )

        escopo = next(
            (
                corpo
                for titulo, corpo in secoes_conteudo
                if titulo == "ESCOPO DA FONTE"
            ),
            "",
        )

        identificacao = ""

        if metadados.get("author"):
            identificacao = (
                f"Autor da fonte: {metadados['author']}.\n"
            )

        if escopo:
            identificacao += (
                "Escopo específico da fonte; confirmar aplicação "
                "à loja no Portal.\n"
            )

        numero = 0

        for titulo, corpo in secoes_conteudo:
            # Preserva o escopo completo nos metadados.
            # Sua identificação resumida acompanha os textos.
            if titulo == "ESCOPO DA FONTE":
                continue

            prefixo = f"{identificacao}{titulo}\n\n"

            partes = dividir_por_tokens(
                model,
                corpo,
                prefixo,
            )

            for parte in partes:
                numero += 1

                records.append(
                    {
                        "id": f"{file_path.stem}-{numero:03d}",
                        "source": source_url,
                        "text": parte,
                        "metadata": {
                            **metadados,
                            "file": file_path.name,
                            "section": titulo,
                            "scope": escopo,
                            "token_count": contar_tokens(model, parte),
                        },
                    }
                )

        print(f"{file_path.name}: {numero} trechos")

    return records


def main() -> None:
    if not list(DATA_DIR.glob("*.txt")):
        print(f"Nenhum arquivo .txt encontrado em: {DATA_DIR}")
        return

    print("Carregando o modelo de embeddings...")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Limite do modelo: {model.max_seq_length} tokens")

    records = load_chunks(model)

    if not records:
        print("Nenhum trecho encontrado. A base anterior foi mantida.")
        return

    maior_trecho = max(
        record["metadata"]["token_count"]
        for record in records
    )

    print(f"\nTotal de trechos: {len(records)}")
    print(f"Maior trecho: {maior_trecho} tokens")

    embeddings = model.encode(
        [record["text"] for record in records],
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    for record, embedding in zip(records, embeddings):
        record["embedding"] = embedding.tolist()

    saved_data = {
        "model": MODEL_NAME,
        "max_seq_length": model.max_seq_length,
        "chunks": records,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = OUTPUT_FILE.with_suffix(".json.tmp")

    temporary_file.write_text(
        json.dumps(
            saved_data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary_file.replace(OUTPUT_FILE)

    print(f"\nBase atualizada: {OUTPUT_FILE}")
    print(f"Dimensão dos vetores: {len(records[0]['embedding'])}")


if __name__ == "__main__":
    main()