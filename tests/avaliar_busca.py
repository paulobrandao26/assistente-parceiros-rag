"""
Avaliação da BUSCA: a seção certa aparece entre os trechos achados?

Roda sem chave da API (não chama a IA). Escolha a etapa que quer medir:
    python tests/avaliar_busca.py              # busca completa (híbrida + reranker)
    python tests/avaliar_busca.py semantica    # só a busca por sentido
    python tests/avaliar_busca.py bm25         # só a busca por palavra-chave
    python tests/avaliar_busca.py hibrida      # semântica + BM25 juntas pelo RRF

Assim dá para ver o que cada etapa acrescenta.

Cada linha: (pergunta, seção que deveria ser encontrada).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from buscar import (
    QUANTIDADE_CANDIDATOS,
    QUANTIDADE_TRECHOS,
    busca_palavra_chave,
    busca_semantica,
    buscar,
    carregar_base,
    juntar_por_posicao,
)

# Perguntas usadas para ESCOLHER o modelo e os ajustes da busca.
PERGUNTAS = [
    ("Por que meu repasse foi retido?", "REPASSE RETIDO"),
    ("O que significa repasse retido?", "REPASSE RETIDO"),
    ("Qual o horário que o dinheiro cai na conta?", "HORÁRIO DO CRÉDITO"),
    ("Que horas o repasse é creditado?", "HORÁRIO DO CRÉDITO"),
    ("Qual dia da semana o iFood paga?", "PERÍODO DE APURAÇÃO E FREQUÊNCIA"),
    ("De quanto em quanto tempo recebo o repasse?", "PERÍODO DE APURAÇÃO E FREQUÊNCIA"),
    ("O que acontece se o repasse cair num feriado?", "FERIADOS"),
    ("Como troco minha conta bancária?", "ALTERAÇÃO DA CONTA"),
    ("Posso usar conta de pessoa física?", "DADOS BANCÁRIOS"),
    ("Por que o depósito falhou?", "STATUS DO REPASSE"),
    ("O que quer dizer saldo devedor?", "STATUS DO REPASSE"),
    ("Por que recebi o repasse em vários depósitos?", "DEPÓSITOS FRACIONADOS OU AUSENTES"),
    ("O status está pago mas o dinheiro não apareceu", "DEPÓSITOS FRACIONADOS OU AUSENTES"),
    ("Recebi um valor diferente do esperado, o que faço?", "ATENDIMENTO"),
    ("Quais descontos são tirados do repasse?", "COMO FUNCIONA O REPASSE"),
    ("Pagamento em vale-refeição entra no repasse?", "PAGAMENTOS RECEBIDOS DIRETAMENTE"),
    ("O que é conciliação financeira?", "O QUE É CONCILIAÇÃO FINANCEIRA"),
    ("Como exporto o extrato?", "EXPORTAR O EXTRATO FINANCEIRO"),
    ("Como comparo com meu sistema ERP?", "COMPARAR COM O ERP"),
    ("Onde vejo os valores a receber?", "CONSULTAR SALDO, VALORES A RECEBER E HISTÓRICO"),
    ("Qual a diferença entre valor líquido faturado e valor do repasse?", "VALOR LÍQUIDO FATURADO E VALOR DO REPASSE"),
    ("Como sei se meu repasse é semanal ou mensal?", "IDENTIFICAR O MODELO DE REPASSE"),
    # Mesmos assuntos, escritos de outro jeito (evita "decorar" as perguntas).
    ("Que horas o repasse cai na conta?", "HORÁRIO DO CRÉDITO"),
    ("Que horas cai o repasse?", "HORÁRIO DO CRÉDITO"),
    ("A que horas o pagamento entra?", "HORÁRIO DO CRÉDITO"),
    ("Em que dia o iFood faz o pagamento?", "PERÍODO DE APURAÇÃO E FREQUÊNCIA"),
    ("O repasse é toda semana?", "PERÍODO DE APURAÇÃO E FREQUÊNCIA"),
    ("Meu dinheiro ficou preso, por quê?", "REPASSE RETIDO"),
    ("Um banco bloqueou meu repasse", "REPASSE RETIDO"),
    ("Quero mudar o banco que recebe", "ALTERAÇÃO DA CONTA"),
    ("Onde altero os dados bancários?", "ALTERAÇÃO DA CONTA"),
    ("MEI pode receber em conta pessoal?", "DADOS BANCÁRIOS"),
    ("Caiu feriado na quarta, quando recebo?", "FERIADOS"),
    ("O que significa status agendado?", "STATUS DO REPASSE"),
    ("Por que o valor veio dividido em partes?", "DEPÓSITOS FRACIONADOS OU AUSENTES"),
    ("Como abro um chamado?", "ATENDIMENTO"),
    ("O que é descontado do valor que recebo?", "COMO FUNCIONA O REPASSE"),
    ("Dinheiro pago na entrega passa pelo iFood?", "PAGAMENTOS RECEBIDOS DIRETAMENTE"),
    ("Como baixo o relatório financeiro?", "EXPORTAR O EXTRATO FINANCEIRO"),
]

# Perguntas NOVAS: escritas depois de a busca estar pronta e nunca usadas
# para ajustar nada. Mostram como a busca se sai com perguntas que ela "não viu".
PERGUNTAS_NOVAS = [
    ("O que aparece no Painel Financeiro?", "O QUE O PAINEL MOSTRA"),
    ("O que entra na categoria ajustes?", "CATEGORIAS DO FATURAMENTO"),
    ("Onde vejo as faturas e taxas dos pedidos?", "TELA DE FATURAMENTO"),
    ("O que é o bloco Depósitos desse repasse?", "TELA DE REPASSES"),
    ("Com que frequência o relatório de conciliação é atualizado?", "RELATÓRIO DE CONCILIAÇÃO FINANCEIRA"),
    ("Tenho duas lojas, como vejo o histórico de cada uma?", "CONSULTAR SALDO, VALORES A RECEBER E HISTÓRICO"),
    ("Como comparo as vendas do meu caixa com as do iFood?", "CONFERIR AS VENDAS"),
    ("Como descubro de onde veio uma diferença no extrato?", "ANALISAR OS LANÇAMENTOS"),
    ("O repasse não chegou, o que devo fazer?", "PROBLEMAS COM REPASSE"),
    ("Meu banco precisa ser homologado pela CIP?", "DADOS BANCÁRIOS"),
    ("O que quer dizer status em aberto?", "STATUS DO REPASSE"),
    ("Qual o caminho para mudar a conta de recebimento?", "ALTERAÇÃO DA CONTA"),
]


def ordenar(pergunta: str, etapa: str) -> list[str]:
    """Devolve as seções na ordem que a etapa escolhida encontrou."""
    if etapa == "completa":
        return [t["secao"] for t in buscar(pergunta)]

    if etapa == "semantica":
        indices = busca_semantica(pergunta)
    elif etapa == "bm25":
        indices = busca_palavra_chave(pergunta)
    elif etapa == "hibrida":
        indices = juntar_por_posicao(
            busca_semantica(pergunta)[:QUANTIDADE_CANDIDATOS],
            busca_palavra_chave(pergunta)[:QUANTIDADE_CANDIDATOS],
        )
    else:
        raise SystemExit("Etapa inválida. Use: semantica, bm25, hibrida ou completa.")

    trechos = carregar_base()["trechos"]
    return [trechos[i]["secao"] for i in indices[:QUANTIDADE_TRECHOS]]


def avaliar(titulo: str, perguntas: list[tuple[str, str]], etapa: str) -> None:
    no_primeiro = 0
    entre_os_achados = 0

    print(f"\n=== {titulo} ===")
    for pergunta, esperada in perguntas:
        secoes = ordenar(pergunta, etapa)

        if secoes[0] == esperada:
            no_primeiro += 1
            marca = "OK  "
        elif esperada in secoes:
            entre_os_achados += 1
            marca = "OK* "  # achou, mas não em 1º lugar
        else:
            marca = "ERRO"

        print(f"{marca} {pergunta}  ->  {secoes[0]}")

    total = len(perguntas)
    print(f"Em 1º lugar: {no_primeiro}/{total}")
    print(f"Entre os {QUANTIDADE_TRECHOS} enviados à IA: {no_primeiro + entre_os_achados}/{total}")


def main() -> None:
    etapa = sys.argv[1] if len(sys.argv) > 1 else "completa"
    print(f"Etapa medida: {etapa}")
    avaliar("Perguntas usadas nos ajustes", PERGUNTAS, etapa)
    avaliar("Perguntas novas (nunca usadas nos ajustes)", PERGUNTAS_NOVAS, etapa)


if __name__ == "__main__":
    main()
