import streamlit as st

from aplicacao import assistente


st.set_page_config(
    page_title="Apoio ao parceiro",
    page_icon="🍽️",
    layout="centered",
)

st.caption("PROTÓTIPO · CONSULTA A DOCUMENTOS PÚBLICOS")
st.title("Apoio ao parceiro")

st.write(
    "Encontre orientações para dúvidas comuns "
    "de restaurantes parceiros."
)

st.caption(
    "Não é uma ferramenta oficial do iFood. "
    "Não acessa sua conta nem seus repasses individuais."
)


def exibir_fonte(fonte: str) -> None:
    """Mostra a fonte sem aceitar outros protocolos de link."""
    if fonte.startswith(("https://", "http://")):
        st.link_button("Abrir documento de referência", fonte)
    else:
        st.caption("Referência:")
        st.text(fonte)


def exibir_complementar(trecho: dict) -> None:
    """Exibe um trecho complementar com sua identificação."""
    st.markdown(
        f"#### {trecho.get('secao') or 'Informação complementar'}"
    )

    if trecho.get("autor"):
        st.caption(f"Autor da fonte: {trecho['autor']}")

    if trecho.get("aviso_escopo"):
        st.caption(trecho["aviso_escopo"])

    st.write(trecho["texto"])
    exibir_fonte(trecho["fonte"])


with st.expander("Diagnóstico técnico"):
    st.write("Interface: revisão 3")

    st.write("Arquivo do assistente carregado:")
    st.code(str(assistente.__file__), language=None)

    st.write("Modo configurado:")
    st.code(assistente.NOME_MODELO, language=None)

    st.write(
        "Limite de tokens da geração:",
        assistente.MAXIMO_TOKENS_RESPOSTA,
    )

    st.caption(
        "No modo extrativo, não há geração de texto por LLM. "
        "O valor zero não limita os trechos exibidos."
    )


with st.container(border=True):
    st.subheader("Faça sua pergunta")

    with st.form("formulario_pergunta"):
        pergunta = st.text_input(
            "Sua dúvida",
            placeholder="Ex.: Onde consulto os valores a receber?",
        )

        enviado = st.form_submit_button("Buscar resposta")


if enviado:
    st.session_state.pop("resultado_assistente", None)
    st.session_state.pop("pergunta_assistente", None)

    pergunta_limpa = pergunta.strip()

    if not pergunta_limpa:
        st.warning("Digite uma pergunta para continuar.")
    else:
        try:
            with st.spinner("Consultando os documentos..."):
                resultado = assistente.responder(pergunta_limpa)

            st.session_state["resultado_assistente"] = resultado
            st.session_state["pergunta_assistente"] = pergunta_limpa

        except Exception as erro:
            st.error("Não foi possível concluir a consulta.")

            with st.expander("Detalhes técnicos do erro"):
                # Durante o desenvolvimento, ajuda a localizar falhas.
                # Em uma versão pública, prefira logs internos.
                st.exception(erro)


if "resultado_assistente" in st.session_state:
    resultado = st.session_state["resultado_assistente"]

    principal = resultado.get("trecho_principal")
    complementares = resultado.get("complementares", [])

    with st.container(border=True):
        st.subheader("Resultado principal" if principal else "Resposta")

        pergunta_exibida = st.session_state.get(
            "pergunta_assistente"
        )

        if pergunta_exibida:
            st.caption(f"Pergunta: {pergunta_exibida}")

        if principal:
            st.caption(
                "Trecho recuperado da base, sem resumo automático."
            )

        st.write(resultado["resposta"])

        if principal:
            exibir_fonte(principal["fonte"])
        else:
            # Compatibilidade com resultados de versões anteriores.
            for fonte in resultado.get("fontes", []):
                exibir_fonte(fonte)

    if complementares:
        with st.expander("Ver informações complementares"):
            st.caption(
                "Outros resultados da busca. "
                "Podem não ser necessários para sua pergunta."
            )

            for numero, trecho in enumerate(complementares):
                if numero:
                    st.divider()

                exibir_complementar(trecho)

    if principal or complementares:
        st.caption(
            "Os trechos podem não cobrir toda a sua situação. "
            "A base não verifica automaticamente atualizações "
            "das páginas oficiais."
        )