"""Testa a tela com a busca e a IA simuladas (sem baixar modelo e sem gastar a Groq)."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

SRC = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC))

import buscar
import responder

RESPOSTA = {"resposta": "Cai às 18h.", "trechos": []}


class TestTela(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        st.cache_resource.clear()

    def abrir(self, **ia):
        self.enterContext(patch.object(buscar, "carregar_base"))
        self.ia = self.enterContext(patch.object(responder, "responder", **ia))
        return AppTest.from_file(str(SRC / "app.py")).run(timeout=30)

    def test_pergunta_repetida_nao_gasta_a_ia_e_limite_bloqueia(self):
        tela = self.abrir(return_value=RESPOSTA)
        for _ in range(10):
            tela.button[1].click().run()
        self.assertEqual(self.ia.call_count, 1)
        self.assertIn("Cai às 18h.", [m.value for m in tela.markdown])
        tela.button[2].click().run()
        self.assertEqual(self.ia.call_count, 1)
        self.assertIn("limite", tela.info[0].value)

    def test_erro_da_ia_nao_fica_guardado(self):
        tela = self.abrir(return_value={"resposta": responder.MENSAGEM_ERRO_IA, "trechos": []})
        tela.button[1].click().run()
        self.assertEqual(tela.warning[0].value, responder.MENSAGEM_ERRO_IA)
        tela.button[1].click().run()
        self.assertEqual(self.ia.call_count, 2)

    def test_resposta_sem_chave_nao_aparece_depois_que_a_chave_entra(self):
        tela = self.abrir(return_value=RESPOSTA)
        with patch.dict(os.environ, GROQ_API_KEY=""):
            tela.button[1].click().run()
        with patch.dict(os.environ, GROQ_API_KEY="teste"):
            tela.button[1].click().run()
        self.assertEqual(self.ia.call_count, 2)


if __name__ == "__main__":
    unittest.main()
