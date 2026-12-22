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
                                              IA lê pergunta + trechos   ──► resposta + fonte
```

| Arquivo | Passo | O que faz |
|---|---|---|
| `src/preparar_base.py` | Preparar | Lê os `.txt`, cria **um trecho por seção** e gera os vetores (embeddings) |
| `src/buscar.py` | **R**etrieval | Busca híbrida (semântica + BM25), junta as listas com RRF e reordena com um reranker |
| `src/responder.py` | **A**ugmented + **G**eneration | Monta o texto com os trechos numerados e pede a resposta à IA (Groq, gratuita) |
| `src/app.py` | Tela | Interface web em Streamlit |
| `tests/avaliar_busca.py` | Avaliação | 39 perguntas reais com a seção certa esperada |
| `tests/test_rag.py` | Testes | Testes das partes que não dependem da IA |

## Decisões e por quê

- **Um trecho por seção.** Cada seção dos documentos trata de um assunto só (ex.: "REPASSE RETIDO"). Cortar por tamanho misturava assuntos e separava o título da explicação.
- **IA gratuita:** `openai/gpt-oss-20b` na Groq, com temperatura 0 e pouco raciocínio. Medido com a chave real: 6/6 nas respostas, duas vezes seguidas.
- **Modelo de embeddings `multilingual-e5-base`.** Ele entende português melhor que o anterior (MiniLM). Os modelos e5 pedem o prefixo `query:` na pergunta e `passage:` no texto.
- **Busca híbrida.** A semântica entende perguntas com outras palavras ("dinheiro preso" ≈ "retido"). A palavra-chave (BM25) acerta termos exatos ("CIP", "ERP", "MEI") e dá pouco peso para palavras que aparecem em tudo, como "repasse".
- **RRF para juntar.** As duas buscas dão notas em escalas diferentes. O RRF usa só a posição de cada trecho nas listas, então não precisa ajustar pesos.
- **Reranker no fim.** A busca por vetores compara a pergunta e o trecho separados. O reranker (cross-encoder `mmarco-mMiniLMv2`) lê os dois juntos e é mais preciso, mas é mais lento, por isso só roda nos 15 candidatos.
- **4 trechos para a IA.** Se a seção certa não ficar em 1º lugar, ela ainda chega ao texto que a IA lê.
- **Regras no prompt contra invenção.** A IA só pode usar os trechos, deve dizer "Não encontrei essa informação" quando eles não respondem e precisa citar a fonte.

## Resultado da avaliação da busca

Dois grupos de perguntas, cada uma com a seção certa esperada:

- **Perguntas de ajuste (39):** usadas para escolher o modelo e os ajustes. Tem 22 diretas e 17 escritas de outro jeito.
- **Perguntas novas (12):** escritas depois de a busca estar pronta e nunca usadas para ajustar nada. Elas mostram como a busca se sai com perguntas que ela "não viu".

Todos os números abaixo saem de `python tests/avaliar_busca.py <etapa>`.

| Etapa | Ajuste: 1º lugar | Ajuste: entre os 4 enviados | Novas: 1º lugar | Novas: entre os 4 enviados |
|---|---|---|---|---|
| `semantica` (e5-base) | 30/39 | 34/39 | 11/12 | 11/12 |
| `bm25` (palavra-chave) | 20/39 | 33/39 | 9/12 | 12/12 |
| `hibrida` (semântica + BM25 + RRF) | 28/39 | 35/39 | 10/12 | 11/12 |
| **`completa` (híbrida + reranker)** | **33/39** | **38/39** | **11/12** | **11/12** |

O que os números mostram:

- O reranker é a etapa que mais ajuda nas perguntas de ajuste: de 28 para 33 em 1º lugar.
- Nas perguntas novas, a busca completa empatou com a só semântica (11 de 12). Com só 12 perguntas, ainda não dá para dizer que ela é melhor nesse grupo.
- Também testei modelos semânticos maiores (`e5-large`, `bge-m3`) e outro reranker (`bge-reranker-v2-m3`). Nenhum foi melhor.

Exemplo que motivou a busca híbrida: "Que horas o repasse cai na conta?" trazia "FERIADOS" só com a busca semântica. Agora traz "HORÁRIO DO CRÉDITO" em 1º lugar.

Erros que continuam:
- "O que é descontado do valor que recebo?"
- "Como sei se meu repasse é semanal ou mensal?" A seção que vem em 1º também responde.
- "Como comparo as vendas do meu caixa com as do iFood?" Vem "Comparar com o ERP" em vez de "Conferir as vendas".

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

copy .env.example .env            # coloque sua GROQ_API_KEY no .env (grátis em console.groq.com/keys)
python src/preparar_base.py       # gera data/base.json
streamlit run src/app.py          # abre a tela
```

Na primeira vez, o programa baixa os modelos de busca (cerca de 1,5 GB). Pode demorar alguns minutos; não está travado.

Sem chave da API, o app funciona em **modo sem IA**: mostra o trecho mais parecido, sem gerar texto. Nesse modo ninguém confere se o trecho responde à pergunta. As recusas ("Não encontrei essa informação", "não tenho acesso à sua conta") vêm das regras 2 e 3 do prompt e só funcionam com a IA ligada.

Testes:

```bash
python -m unittest discover tests   # testes rápidos (a IA é simulada, sem custo)
python tests/avaliar_busca.py       # mede a busca
python tests/avaliar_respostas.py   # mede as respostas da IA (precisa da chave)
```

## Limitações

- A base tem só 3 artigos (26 trechos); perguntas fora disso não têm resposta.
- Os textos são resumos dos artigos e não se atualizam sozinhos.
- No ar, cada visita pode fazer 10 perguntas, para não gastar o limite grátis da Groq. A chave fica nos *Secrets* do servidor, nunca no código.
- A tabela de palavras dos modelos fica em meia precisão (`bfloat16`), para caber nos 2,7 GB do Streamlit Community Cloud.
- A IA grátis (`gpt-oss-20b` na Groq) às vezes devolve resposta vazia; o código tenta de novo uma vez. `tests/avaliar_respostas.py` confere 6 casos: cita a fonte, diz "Não encontrei" fora do tema e não inventa valores da loja.
