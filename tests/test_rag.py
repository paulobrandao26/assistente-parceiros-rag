"""
Testes rápidos das partes que não dependem da IA.

Rodar:
    python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import responder
from buscar import juntar_por_posicao, separar_palavras
from preparar_base import dividir_em_secoes

TRECHO_FALSO = {"secao": "HORÁRIO", "texto": "HORÁRIO\nCai às 18h.", "fonte": "https://exemplo.com", "nota": 0.9}


class TestDividirEmSecoes(unittest.TestCase):
    def test_um_trecho_por_secao(self):
        texto = "Título: Exemplo\n\nPRIMEIRA\nTexto um.\n\nSEGUNDA\nTexto dois."
        secoes = dividir_em_secoes(texto)

        self.assertEqual([s["secao"] for s in secoes], ["PRIMEIRA", "SEGUNDA"])
        self.assertEqual(secoes[0]["texto"], "PRIMEIRA\nTexto um.")

    def test_cabecalho_sem_titulo_fica_de_fora(self):
        secoes = dividir_em_secoes("Título: Exemplo\nFonte consultada em: hoje.")
        self.assertEqual(secoes, [])

    def test_secoes_ignoradas(self):
        texto = "LIMITES DA CONSULTA\nNão calcula valores.\n\nFERIADOS\nSem regra fixa."
        self.assertEqual([s["secao"] for s in dividir_em_secoes(texto)], ["FERIADOS"])


class TestBusca(unittest.TestCase):
    def test_separar_palavras_tira_acento_e_palavras_comuns(self):
        self.assertEqual(separar_palavras("Qual é o HORÁRIO do crédito?"), ["horario", "credito"])

    def test_rrf_sobe_quem_esta_bem_nas_duas_listas(self):
        # O trecho 2 é 2º nas duas listas; o 0 e o 1 são 1º em uma só e último na outra.
        self.assertEqual(juntar_por_posicao([0, 2, 3, 1], [1, 2, 3, 0])[0], 2)


class TestResponder(unittest.TestCase):
    def test_pergunta_vazia_nao_busca(self):
        with patch.object(responder, "buscar") as busca:
            resultado = responder.responder("   ")
        busca.assert_not_called()
        self.assertEqual(resultado["trechos"], [])

    def test_sem_chave_mostra_o_trecho(self):
        with patch.object(responder, "buscar", return_value=[TRECHO_FALSO]), \
             patch.dict("os.environ", {"ANTHROPIC_API_KEY": ""}):
            resultado = responder.responder("Que horas cai?")
        self.assertIn("Cai às 18h.", resultado["resposta"])

    def test_contexto_numera_os_trechos(self):
        contexto = responder.montar_contexto([TRECHO_FALSO, TRECHO_FALSO])
        self.assertIn("[1] Fonte: https://exemplo.com", contexto)
        self.assertIn("[2] Fonte:", contexto)


if __name__ == "__main__":
    unittest.main()
