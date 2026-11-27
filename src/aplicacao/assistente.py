import re
import unicodedata

from busca.buscar_trechos import buscar_trechos


NOME_MODELO = "Modo extrativo — sem modelo gerador"
MAXIMO_TOKENS_RESPOSTA = 0

# Limite provisório, não uma probabilidade de acerto.
PONTUACAO_MINIMA = 0.25

MENSAGEM_SEM_EVIDENCIA = (
    "Não encontrei informações suficientemente relacionadas "
    "à pergunta na documentação disponível. "
    "Posso ajudar com dúvidas sobre repasses, "
    "Painel Financeiro e conciliação."
)

MENSAGEM_DADOS_INDIVIDUAIS = (
    "Não consigo consultar ou confirmar valores, datas ou o status "
    "do repasse da sua loja, pois não tenho acesso à sua conta. "
    "Consulte o Painel Financeiro do Portal do Parceiro e abra "
    "o detalhamento do repasse para verificar os valores, "
    "a situação e os depósitos programados."
)


def normalizar_texto(texto: str) -> str:
    """Remove acentos e diferenças de maiúsculas e espaços."""
    texto = unicodedata.normalize("NFD", texto.casefold())

    texto = "".join(
        caractere
        for caractere in texto
        if unicodedata.category(caractere) != "Mn"
    )

    return " ".join(texto.split())


def solicita_dados_individuais(pergunta: str) -> bool:
    """
    Identifica alguns pedidos de dados particulares.

    É uma heurística: padrões simples que precisam
    ser avaliados com diferentes perguntas.
    """
    texto = normalizar_texto(pergunta)

    padroes = (
        r"\bquanto\b.{0,100}\b"
        r"(?:vou|vamos|vai|iremos|irei)\s+receber\b",

        r"\bquanto\b.{0,80}\b"
        r"(?:receberei|receberemos)\b",

        r"\b(?:qual|quanto|consulte|consultar|mostre|mostrar|veja|ver)"
        r"\b.{0,60}\b(?:meu|minha)\s+"
        r"(?:saldo|extrato|faturamento)\b",

        r"\b(?:qual|quanto|consulte|mostre|veja)"
        r"\b.{0,60}\bvalor\b.{0,40}\b"
        r"(?:meu repasse|meu pagamento|minha loja|meu restaurante)\b",

        r"\bmeu\s+(?:repasse|pagamento|deposito)\b"
        r".{0,40}\b"
        r"(?:caiu|entrou|foi pago|esta agendado|esta retido)\b",

        r"\bquando\b.{0,80}\b"
        r"(?:vou receber|receberei|meu repasse|meu pagamento)\b",
    )

    return any(
        re.search(padrao, texto)
        for padrao in padroes
    )


def remover_duplicatas(trechos: list[dict]) -> list[dict]:
    """Remove textos idênticos da mesma fonte."""
    vistos = set()
    unicos = []

    for trecho in trechos:
        chave = (
            trecho["fonte"],
            " ".join(trecho["texto"].casefold().split()),
        )

        if chave in vistos:
            continue

        vistos.add(chave)
        unicos.append(trecho)

    return unicos


def preparar_trecho(trecho: dict) -> dict:
    """
    Separa o conteúdo da identificação já presente nos metadados.

    Não resume nem reescreve os fatos do documento.
    """
    metadados = trecho.get("metadados", {})
    texto = trecho["texto"].strip()
    secao = trecho.get("secao", "").strip()

    autor = str(metadados.get("author", "")).strip().rstrip(".")

    # Os prefixos são acrescentados pelo embed_documents.py.
    # Sua informação será exibida separadamente na interface.
    if autor:
        texto = re.sub(
            r"\AAutor da fonte:[^\n]*(?:\n|$)",
            "",
            texto,
            count=1,
        ).lstrip()

    aviso_escopo = (
        "Escopo específico da fonte; confirmar aplicação "
        "à loja no Portal."
    )

    possui_escopo = bool(metadados.get("scope"))

    if possui_escopo and texto.startswith(aviso_escopo):
        texto = texto[len(aviso_escopo):].lstrip()

    # Evita repetir o título dentro do corpo.
    primeira_linha, separador, restante = texto.partition("\n")

    if secao and primeira_linha.strip() == secao:
        texto = restante.strip() if separador else ""

    return {
        "secao": secao,
        "texto": texto,
        "fonte": trecho["fonte"],
        "autor": autor,
        "aviso_escopo": (
            "Fonte com escopo específico; confirme a aplicação "
            "e os nomes das telas no Portal da sua loja."
            if possui_escopo
            else ""
        ),
    }


def formatar_principal(trecho: dict) -> str:
    """Monta o resultado principal sem gerar informações novas."""
    partes = []

    if trecho["autor"]:
        partes.append(f"*Fonte de autoria de {trecho['autor']}.*")

    if trecho["aviso_escopo"]:
        partes.append(trecho["aviso_escopo"])

    partes.append(trecho["texto"])

    return "\n\n".join(
        parte
        for parte in partes
        if parte
    )


def montar_resultado_mensagem(mensagem: str) -> dict:
    """Mantém o mesmo formato de retorno em todos os caminhos."""
    return {
        "resposta": mensagem,
        "fontes": [],
        "trecho_principal": None,
        "complementares": [],
    }


def responder(pergunta: str) -> dict:
    """Retorna o trecho principal e os complementares separados."""
    if not isinstance(pergunta, str) or not pergunta.strip():
        return montar_resultado_mensagem(
            "Digite uma pergunta sobre os documentos."
        )

    pergunta = pergunta.strip()

    if solicita_dados_individuais(pergunta):
        return montar_resultado_mensagem(
            MENSAGEM_DADOS_INDIVIDUAIS
        )

    trechos = buscar_trechos(pergunta)

    trechos_filtrados = [
        trecho
        for trecho in trechos
        if trecho["pontuacao"] >= PONTUACAO_MINIMA
    ]

    trechos_utilizados = remover_duplicatas(trechos_filtrados)

    if not trechos_utilizados:
        return montar_resultado_mensagem(
            MENSAGEM_SEM_EVIDENCIA
        )

    preparados = [
        preparar_trecho(trecho)
        for trecho in trechos_utilizados
    ]

    principal = preparados[0]
    complementares = preparados[1:]

    return {
        "resposta": formatar_principal(principal),
        # Na interface antiga, mostra apenas a fonte do texto visível.
        "fontes": [principal["fonte"]],
        "trecho_principal": principal,
        "complementares": complementares,
    }


def main() -> None:
    pergunta = input("Faça uma pergunta sobre os documentos: ")

    try:
        resultado = responder(pergunta)
    except (OSError, ValueError, RuntimeError) as erro:
        print(f"\nNão foi possível processar a pergunta: {erro}")
        return

    print(f"\nResultado principal:\n{resultado['resposta']}")

    if resultado["fontes"]:
        print("\nFonte do resultado principal:")

        for fonte in resultado["fontes"]:
            print(f"- {fonte}")

    if resultado["complementares"]:
        print("\nInformações complementares:")

        for trecho in resultado["complementares"]:
            print(f"\nSeção: {trecho['secao']}")
            print(formatar_principal(trecho))
            print(f"Fonte: {trecho['fonte']}")


if __name__ == "__main__":
    main()