# Apoio ao parceiro · assistente RAG

Protótipo que responde dúvidas de restaurantes parceiros sobre **repasses, Painel Financeiro e conciliação**. Ele usa só artigos públicos do Blog para Parceiros do iFood.

> Projeto pessoal e independente. Não é uma ferramenta oficial do iFood e não acessa a conta de nenhuma loja.

## Como funciona (RAG em 3 passos)

RAG significa *Retrieval-Augmented Generation*: antes de a IA responder, o sistema **busca** os trechos certos nos documentos e entrega esses trechos junto com a pergunta. Assim a IA responde com base nos documentos, e não "de cabeça".

```
          PREPARAR (1 vez)                        A CADA PERGUNTA
 .txt ──► dividir por seção ──► vetores ──► base.json
                                              │
 pergunta ──► vetor da pergunta ──► comparar ─┘──► 4 trechos mais parecidos
                                                          │
                                  Claude lê pergunta + trechos ──► resposta + fonte
```

| Arquivo | Passo | O que faz |
|---|---|---|
| `src/preparar_base.py` | Preparar | Lê os `.txt`, cria **um trecho por seção** e gera os vetores (embeddings) |
| `src/buscar.py` | **R**etrieval | Transforma a pergunta em vetor e pega os 4 trechos mais parecidos (similaridade de cosseno) |
| `src/responder.py` | **A**ugmented + **G**eneration | Monta o texto com os trechos numerados e pede a resposta ao Claude |
| `src/app.py` | Tela | Interface web em Streamlit |
| `tests/avaliar_busca.py` | Avaliação | 22 perguntas reais com a seção certa esperada |
| `tests/test_rag.py` | Testes | Testes das partes que não dependem da IA |

## Decisões e por quê

- **Um trecho por seção.** Cada seção dos documentos trata de um assunto só (ex.: "REPASSE RETIDO"). Cortar por tamanho misturava assuntos e separava o título da explicação.
- **Modelo de embeddings `multilingual-e5-base`.** Ele entende português melhor que o anterior (MiniLM). Os modelos e5 pedem o prefixo `query:` na pergunta e `passage:` no texto.
- **Só busca semântica.** Testei misturar com busca por palavra-chave, mas ela piorou: a palavra "repasse" aparece em quase todo trecho e puxava resultados errados.
- **4 trechos para a IA.** A seção certa às vezes vem em 2º, 3º ou 4º lugar. Mandar 4 trechos curtos garante que ela esteja no texto que a IA lê.
- **Regras no prompt contra invenção.** A IA só pode usar os trechos, deve dizer "Não encontrei essa informação" quando eles não respondem e precisa citar a fonte.

## Resultado da avaliação da busca

| Versão | Seção certa em 1º lugar | Seção certa entre os trechos enviados à IA |
|---|---|---|
| Antes (MiniLM + busca híbrida, trechos por tamanho) | 10 de 22 | 12 de 22 |
| **Agora** (e5-base, um trecho por seção) | **19 de 22** | **22 de 22** |

Erro que continua: "Qual dia da semana o iFood paga?" fica em 4º lugar, porque o texto diz "quartas-feiras" e não "dia da semana". Como vão 4 trechos para a IA, a resposta ainda sai certa.

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

copy .env.example .env            # coloque sua ANTHROPIC_API_KEY no .env
python src/preparar_base.py       # gera data/base.json
streamlit run src/app.py          # abre a tela
```

Sem chave da API, o app funciona em **modo sem IA**: mostra o trecho mais parecido, sem gerar texto.

Testes:

```bash
python -m unittest discover tests
python tests/avaliar_busca.py
```

## Limitações

- A base tem só 3 artigos (26 trechos); perguntas fora disso não têm resposta.
- Os textos são resumos dos artigos e não se atualizam sozinhos.
- A avaliação mede a busca. A qualidade da resposta da IA ainda é conferida à mão.
