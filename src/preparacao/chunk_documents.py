import re
from pathlib import Path


RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DATA_DIR = RAIZ_PROJETO / "data" / "documents"

# Limite em caracteres, não em tokens.
CHUNK_SIZE = 800
OVERLAP = 120


def eh_titulo_secao(linha: str) -> bool:
    """Reconhece títulos em maiúsculas usados nos documentos."""
    linha = linha.strip()

    return (
        bool(linha)
        and len(linha) <= 120
        and any(caractere.isalpha() for caractere in linha)
        and linha.isupper()
        and not linha.startswith(("-", "*", "http://", "https://"))
    )


def separar_secoes(texto: str) -> list[tuple[str, str]]:
    """Separa o documento pelos títulos em maiúsculas."""
    secoes = []
    titulo_atual = ""
    linhas_corpo = []

    def adicionar_secao() -> None:
        corpo = "\n".join(linhas_corpo).strip()

        if corpo:
            secoes.append((titulo_atual, corpo))

    for linha in texto.splitlines():
        if eh_titulo_secao(linha):
            adicionar_secao()
            titulo_atual = linha.strip()
            linhas_corpo = []
        else:
            linhas_corpo.append(linha)

    adicionar_secao()

    return secoes


def dividir_bloco(
    texto: str,
    limite: int,
    overlap: int,
) -> list[str]:
    """Divide blocos longos, preferindo parágrafos e frases completas."""
    partes = []
    inicio = 0

    while inicio < len(texto):
        fim = min(inicio + limite, len(texto))

        if fim < len(texto):
            # Evita criar um pedaço muito pequeno por uma quebra precoce.
            minimo = inicio + limite // 2

            fronteira = texto.rfind("\n\n", minimo, fim)

            if fronteira == -1:
                fronteira = texto.rfind(". ", minimo, fim)

                if fronteira != -1:
                    fronteira += 1

            if fronteira == -1:
                fronteira = texto.rfind("\n", minimo, fim)

            if fronteira == -1:
                fronteira = texto.rfind(" ", minimo, fim)

            if fronteira > inicio:
                fim = fronteira

        parte = texto[inicio:fim].strip()

        if parte:
            partes.append(parte)

        if fim >= len(texto):
            break

        proximo_inicio = max(inicio + 1, fim - overlap)

        # Não começa no meio de uma palavra quando há sobreposição.
        if overlap:
            while (
                proximo_inicio < fim
                and not texto[proximo_inicio - 1].isspace()
            ):
                proximo_inicio += 1

        inicio = proximo_inicio

    return partes


def split_into_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """
    Divide por seção e limita o tamanho de cada trecho.

    A sobreposição ocorre apenas dentro de uma seção longa,
    nunca entre assuntos diferentes.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size precisa ser maior que zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap precisa estar entre zero e chunk_size.")

    texto = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    if not texto:
        return []

    chunks = []

    for titulo, corpo in separar_secoes(texto):
        secao_completa = f"{titulo}\n\n{corpo}" if titulo else corpo

        if len(secao_completa) <= chunk_size:
            chunks.append(secao_completa)
            continue

        prefixo = f"{titulo}\n\n" if titulo else ""
        limite_corpo = chunk_size - len(prefixo)

        # Para limites muito pequenos, divide sem repetir o título.
        if limite_corpo <= 0:
            chunks.extend(
                dividir_bloco(
                    secao_completa,
                    chunk_size,
                    overlap,
                )
            )
            continue

        overlap_efetivo = min(overlap, limite_corpo - 1)

        partes = dividir_bloco(
            corpo,
            limite_corpo,
            overlap_efetivo,
        )

        chunks.extend(prefixo + parte for parte in partes)

    return chunks


def extrair_url(linha: str) -> str:
    """Aceita URL simples ou link copiado no formato Markdown."""
    linha = linha.strip()

    link_markdown = re.fullmatch(
        r"\[[^\]]*\]\((https?://[^)\s]+)\)",
        linha,
    )

    if link_markdown:
        return link_markdown.group(1)

    if re.fullmatch(r"https?://\S+", linha):
        return linha

    raise ValueError(
        "A primeira linha deve conter a URL da fonte."
    )


def main() -> None:
    files = sorted(DATA_DIR.glob("*.txt"))

    if not files:
        print(f"Nenhum arquivo .txt encontrado em: {DATA_DIR}")
        return

    for file_path in files:
        texto = file_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not texto:
            print(f"Arquivo vazio: {file_path.name}")
            continue

        lines = texto.splitlines()

        try:
            source_url = extrair_url(lines[0])
        except ValueError as erro:
            print(f"Arquivo {file_path.name}: {erro}")
            continue

        document_text = "\n".join(lines[1:]).strip()

        if not document_text:
            print(f"Sem conteúdo depois do link: {file_path.name}")
            continue

        chunks = split_into_chunks(
            document_text,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )

        print(f"\nDocumento: {file_path.name}")
        print(f"Total de trechos: {len(chunks)}")

        for number, chunk in enumerate(chunks, start=1):
            print(
                f"\nTrecho {number}/{len(chunks)} "
                f"— {len(chunk)} caracteres"
            )
            print(f"Fonte: {source_url}")
            print(chunk)


if __name__ == "__main__":
    main()