"""
Tela web do assistente (Streamlit).

Rodar:
    streamlit run src/app.py
"""

import streamlit as st

from responder import responder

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

if pergunta and pergunta.strip():
    st.caption(f"Pergunta: {pergunta}")
    with st.spinner("Buscando nos documentos..."):
        resultado = responder(pergunta)

    st.subheader("Resposta")
    st.write(resultado["resposta"])

    with st.expander("Trechos usados para responder"):
        for numero, trecho in enumerate(resultado["trechos"], start=1):
            st.markdown(f"**[{numero}] {trecho['secao']}** · nota do reranker {trecho['nota']:.2f}")
            st.text(trecho["texto"])
            st.link_button("Abrir fonte", trecho["fonte"])
