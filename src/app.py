"""
Tela web do assistente (Streamlit).

Rodar:
    streamlit run src/app.py
"""

import os

import streamlit as st

from buscar import carregar_base
from responder import MENSAGEM_ERRO_IA, responder

# O plano grátis da Groq tem poucos pedidos por dia, divididos entre todos os visitantes.
# shortcut: recarregar a página zera a conta; limitar por IP se houver abuso.
MAXIMO_PERGUNTAS = 10


@st.cache_resource(show_spinner="Ligando o assistente. A primeira vez leva cerca de um minuto...")
def preparar():
    """Carrega os modelos uma vez só, mesmo com vários visitantes chegando juntos."""
    carregar_base()


@st.cache_data(max_entries=200, show_spinner="Buscando nos documentos...")
def responder_uma_vez(pergunta: str, com_ia: bool) -> dict:
    """Pergunta repetida não gasta a IA de novo. `com_ia` separa as respostas de antes e depois da chave."""
    resultado = responder(pergunta)
    if resultado["resposta"] == MENSAGEM_ERRO_IA:
        raise RuntimeError(MENSAGEM_ERRO_IA)  # erro não fica guardado
    return resultado


st.set_page_config(page_title="Apoio ao parceiro", page_icon="🍽️")

st.title("Apoio ao parceiro")
st.write("Tire dúvidas sobre repasses, Painel Financeiro e conciliação.")
st.caption(
    "Protótipo independente, feito com artigos públicos. "
    "Não é uma ferramenta oficial e não acessa a sua conta."
)

EXEMPLOS = [
    "Por que meu repasse foi retido?",
    "Que horas o repasse cai na conta?",
    "Como troco minha conta bancária?",
]

pergunta = None

with st.form("formulario"):
    # max_chars: limita o tamanho da pergunta (menos custo e menos abuso).
    digitada = st.text_input("Sua pergunta", max_chars=300)
    if st.form_submit_button("Perguntar", type="primary"):
        pergunta = digitada

# Botões de exemplo: quem nunca usou já vê o que pode perguntar.
st.caption("Ou clique em um exemplo:")
colunas = st.columns(len(EXEMPLOS))
for coluna, exemplo in zip(colunas, EXEMPLOS):
    if coluna.button(exemplo, use_container_width=True):
        pergunta = exemplo

preparar()

if pergunta and pergunta.strip():
    feitas = st.session_state.get("feitas", 0)
    if feitas >= MAXIMO_PERGUNTAS:
        st.info(f"Você chegou ao limite de {MAXIMO_PERGUNTAS} perguntas deste teste gratuito.")
        st.stop()
    st.session_state["feitas"] = feitas + 1

    st.caption(f"Pergunta: {pergunta}")
    try:
        resultado = responder_uma_vez(pergunta.strip(), bool(os.environ.get("GROQ_API_KEY")))
    except RuntimeError as erro:
        st.warning(str(erro))
        st.stop()

    st.subheader("Resposta")
    st.write(resultado["resposta"])

    with st.expander("Trechos usados para responder"):
        for numero, trecho in enumerate(resultado["trechos"], start=1):
            st.markdown(f"**[{numero}] {trecho['secao']}** · nota do reranker {trecho['nota']:.2f}")
            st.text(trecho["texto"])
            st.link_button("Abrir fonte", trecho["fonte"])
