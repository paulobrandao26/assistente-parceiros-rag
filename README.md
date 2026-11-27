# Apoio ao parceiro · assistente RAG

Protótipo que responde dúvidas de restaurantes parceiros sobre **repasses, Painel Financeiro e conciliação**. Ele usa só artigos públicos do Blog para Parceiros do iFood.

> Projeto pessoal e independente. Não é uma ferramenta oficial do iFood e não acessa a conta de nenhuma loja.

## Como funciona (RAG em 3 passos)

RAG significa *Retrieval-Augmented Generation*: antes de a IA responder, o sistema **busca** os trechos certos nos documentos e entrega esses trechos junto com a pergunta. Assim a IA responde com base nos documentos, e não "de cabeça".

```
          PREPARAR (1 vez)                        A CADA PERGUNTA
 .txt ──► dividir por seção ──► vetores ──► base.json
                                              │
 pergunta ─┬─► busca semântica (sentido) ──────┐
           └─► busca por palavra-chave (BM25) ─┴─► junta (RRF) ─► reranker ─► 4 melhores trechos
                                                                                  │
                                              Claude lê pergunta + trechos ──► resposta + fonte
```

| Arquivo | Passo | O que faz |
|---|---|---|
| `src/preparar_base.py` | Preparar | Lê os `.txt`, cria **um trecho por seção** e gera os vetores (embeddings) |
| `src/buscar.py` | **R**etrieval | Busca híbrida (semântica + BM25), junta as listas com RRF e reordena com um reranker |
| `src/responder.py` | **A**ugmented + **G**eneration | Monta o texto com os trechos numerados e pede a resposta ao Claude |
| `src/app.py` | Tela | Interface web em Streamlit |
| `tests/avaliar_busca.py` | Avaliação | 39 perguntas reais com a seção certa esperada |
| `tests/test_rag.py` | Testes | Testes das partes que não dependem da IA |

## Decisões e por quê

- **Um trecho por seção.** Cada seção dos documentos trata de um assunto só (ex.: "REPASSE RETIDO"). Cortar por tamanho misturava assuntos e separava o título da explicação.
- **Modelo de embeddings `multilingual-e5-base`.** Ele entende português melhor que o anterior (MiniLM). Os modelos e5 pedem o prefixo `query:` na pergunta e `passage:` no texto.
- **Busca híbrida.** A semântica entende perguntas com outras palavras ("dinheiro preso" ≈ "retido"). A palavra-chave (BM25) acerta termos exatos ("CIP", "ERP", "MEI") e dá pouco peso para palavras que aparecem em tudo, como "repasse".
- **RRF para juntar.** As duas buscas dão notas em escalas diferentes. O RRF usa só a posição de cada trecho nas listas, então não precisa ajustar pesos.
- **Reranker no fim.** A busca por vetores compara a pergunta e o trecho separados. O reranker (cross-encoder `mmarco-mMiniLMv2`) lê os dois juntos e é mais preciso, mas é mais lento, por isso só roda nos 15 candidatos.
- **4 trechos para a IA.** Se a seção certa não ficar em 1º lugar, ela ainda chega ao texto que a IA lê.
- **Regras no prompt contra invenção.** A IA só pode usar os trechos, deve dizer "Não encontrei essa informação" quando eles não respondem e precisa citar a fonte.

## Resultado da avaliação da busca

Teste com 39 perguntas: 22 diretas e 17 escritas de outro jeito, para não "decorar" as perguntas.

| Versão | Seção certa em 1º lugar | Entre os 4 trechos enviados à IA |
|---|---|---|
| Só semântica (e5-base) | 30 de 39 | 34 de 39 |
| Só palavra-chave (BM25) | 20 de 39 | 33 de 39 |
| Híbrida (semântica + BM25 + RRF) | 27 de 39 | 36 de 39 |
| **Híbrida + reranker (atual)** | **33 de 39** | **37 de 39** |

Também testei modelos semânticos maiores (`e5-large`, `bge-m3`) e outro reranker (`bge-reranker-v2-m3`). Nenhum deles foi melhor.

Exemplo que motivou a mudança: "Que horas o repasse cai na conta?" trazia "FERIADOS" só com a busca semântica. Agora traz "HORÁRIO DO CRÉDITO" em 1º lugar.

Erros que continuam: "O que é descontado do valor que recebo?" e "Como sei se meu repasse é semanal ou mensal?". No segundo, a seção que vem em 1º ("Período de apuração e frequência") também responde à pergunta.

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
