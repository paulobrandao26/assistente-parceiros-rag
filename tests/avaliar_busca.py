"""
Avaliação da BUSCA: a seção certa aparece entre os trechos achados?

Roda sem chave da API (não chama a IA):
    python tests/avaliar_busca.py

Cada linha: (pergunta, seção que deveria ser encontrada).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from buscar import QUANTIDADE_TRECHOS, buscar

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
]


def main() -> None:
    no_primeiro = 0
    entre_os_achados = 0

    for pergunta, esperada in PERGUNTAS:
        secoes = [t["secao"] for t in buscar(pergunta)]

        if secoes[0] == esperada:
            no_primeiro += 1
            marca = "OK  "
        elif esperada in secoes:
            entre_os_achados += 1
            marca = "OK* "  # achou, mas não em 1º lugar
        else:
            marca = "ERRO"

        print(f"{marca} {pergunta}  ->  {secoes[0]}")

    total = len(PERGUNTAS)
    print(f"\nEm 1º lugar: {no_primeiro}/{total}")
    print(f"Entre os {QUANTIDADE_TRECHOS} enviados à IA: {no_primeiro + entre_os_achados}/{total}")


if __name__ == "__main__":
    main()
