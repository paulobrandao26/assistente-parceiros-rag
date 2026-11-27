import sys
import unittest
from pathlib import Path
from unittest.mock import patch


RAIZ_PROJETO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_PROJETO / "src"))

from aplicacao import assistente


def criar_trecho(texto, secao, pontuacao=0.8):
    """Cria um resultado fictício no formato usado pela busca."""
    return {
        "texto": texto,
        "fonte": "https://example.com/documentacao",
        "secao": secao,
        "pontuacao": pontuacao,
        "metadados": {},
    }


class TestesAssistente(unittest.TestCase):
    def test_pergunta_vazia_nao_executa_busca(self):
        with patch.object(assistente, "buscar_trechos") as busca:
            resultado = assistente.responder("   ")

        busca.assert_not_called()
        self.assertEqual(resultado["fontes"], [])
        self.assertIsNone(resultado["trecho_principal"])

    def test_valor_individual_nao_executa_busca(self):
        perguntas = (
            "Quanto meu restaurante vai receber amanhã?",
            "Quanto vou receber?",
            "Qual é meu saldo?",
            "Quando meu repasse vai cair?",
        )

        for pergunta in perguntas:
            with self.subTest(pergunta=pergunta):
                with patch.object(
                    assistente,
                    "buscar_trechos",
                ) as busca:
                    resultado = assistente.responder(pergunta)

                busca.assert_not_called()
                self.assertEqual(
                    resultado["resposta"],
                    assistente.MENSAGEM_DADOS_INDIVIDUAIS,
                )
                self.assertEqual(resultado["fontes"], [])

    def test_orientacao_de_consulta_passa_pela_busca(self):
        perguntas = (
            "Onde consulto o saldo do meu restaurante?",
            "Como funciona o repasse?",
            "Onde vejo os depósitos do repasse?",
        )

        for pergunta in perguntas:
            with self.subTest(pergunta=pergunta):
                with patch.object(
                    assistente,
                    "buscar_trechos",
                    return_value=[],
                ) as busca:
                    assistente.responder(pergunta)

                busca.assert_called_once_with(pergunta)

    def test_busca_sem_resultados_retorna_abstencao(self):
        with patch.object(
            assistente,
            "buscar_trechos",
            return_value=[],
        ):
            resultado = assistente.responder(
                "Como renovar meu passaporte?"
            )

        self.assertEqual(
            resultado["resposta"],
            assistente.MENSAGEM_SEM_EVIDENCIA,
        )
        self.assertEqual(resultado["fontes"], [])

    def test_resultado_com_baixa_similaridade_e_descartado(self):
        trecho = criar_trecho(
            texto="Conteúdo sem relação suficiente.",
            secao="EXEMPLO",
            pontuacao=assistente.PONTUACAO_MINIMA - 0.01,
        )

        with patch.object(
            assistente,
            "buscar_trechos",
            return_value=[trecho],
        ):
            resultado = assistente.responder("Pergunta de teste")

        self.assertIsNone(resultado["trecho_principal"])
        self.assertEqual(resultado["complementares"], [])
        self.assertEqual(resultado["fontes"], [])

    def test_principal_e_complementar_ficam_separados(self):
        primeiro = criar_trecho(
            texto="SEÇÃO PRINCIPAL\n\nConteúdo principal.",
            secao="SEÇÃO PRINCIPAL",
        )

        segundo = criar_trecho(
            texto="SEÇÃO EXTRA\n\nConteúdo complementar.",
            secao="SEÇÃO EXTRA",
        )
        segundo["fonte"] = "https://example.com/complemento"

        with patch.object(
            assistente,
            "buscar_trechos",
            return_value=[primeiro, segundo],
        ):
            resultado = assistente.responder("Pergunta de teste")

        self.assertIn("Conteúdo principal.", resultado["resposta"])
        self.assertNotIn(
            "Conteúdo complementar.",
            resultado["resposta"],
        )
        self.assertEqual(len(resultado["complementares"]), 1)
        self.assertEqual(
            resultado["complementares"][0]["fonte"],
            segundo["fonte"],
        )
        self.assertEqual(
            resultado["fontes"],
            [primeiro["fonte"]],
        )

    def test_duplicatas_nao_viram_complementares(self):
        trecho = criar_trecho(
            texto="EXEMPLO\n\nMesmo conteúdo.",
            secao="EXEMPLO",
        )

        with patch.object(
            assistente,
            "buscar_trechos",
            return_value=[trecho, dict(trecho)],
        ):
            resultado = assistente.responder("Pergunta de teste")

        self.assertEqual(resultado["complementares"], [])

    def test_identificacao_da_fonte_e_preservada(self):
        trecho = criar_trecho(
            texto=(
                "Autor da fonte: iFood Mercado..\n"
                "Escopo específico da fonte; confirmar aplicação "
                "à loja no Portal.\n"
                "CONSULTA\n\n"
                "Acesse o menu Financeiro."
            ),
            secao="CONSULTA",
        )

        trecho["metadados"] = {
            "author": "iFood Mercado.",
            "scope": "Orientações específicas da fonte.",
        }

        with patch.object(
            assistente,
            "buscar_trechos",
            return_value=[trecho],
        ):
            resultado = assistente.responder("Onde consultar?")

        principal = resultado["trecho_principal"]

        self.assertEqual(principal["autor"], "iFood Mercado")
        self.assertTrue(principal["aviso_escopo"])
        self.assertEqual(
            principal["texto"],
            "Acesse o menu Financeiro.",
        )
        self.assertNotIn("Mercado..", resultado["resposta"])

    def test_formato_de_retorno_consistente(self):
        with patch.object(
            assistente,
            "buscar_trechos",
            return_value=[],
        ):
            resultado = assistente.responder("Pergunta de teste")

        self.assertEqual(
            set(resultado),
            {
                "resposta",
                "fontes",
                "trecho_principal",
                "complementares",
            },
        )


if __name__ == "__main__":
    unittest.main()