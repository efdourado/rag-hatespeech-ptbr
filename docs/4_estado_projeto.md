# Estado do projeto

Atualizado em 18 de dezembro de 2026. As decisões, com data e motivo, estão em
`12_decisoes.md`; o desenho dos experimentos, em `15_plano_experimentos_finais.md`.

## Objetivo e pergunta

Avaliar se recuperar exemplos rotulados do treino (RAG) melhora a classificação de
ofensividade em português brasileiro, em comparação com o mesmo LLM sem recuperação.
Um estudo de ironia com o MultiPICo em português foi feito na validação e encerrado, porque
trata de conversas gerais e não de ofensas.

## Pontos fixos

- `offensive_label` é o alvo do experimento principal.
- Sarcasmo não é rótulo do HateBRXplain. Os *rationales* justificam ofensividade.
- O índice de recuperação contém somente itens de treino.
- Cada teste é avaliado uma única vez, com a configuração já congelada.
- O RAG é considerado útil se ganhar ao menos 6 pontos de F1 sobre o mesmo LLM.

## Resultados na validação

Experimento 1, ofensividade, 706 comentários, Llama 3.1 8B Instruct:

| Sistema | F1 ofensivo | Precisão | Revocação |
|---|---|---|---|
| TF-IDF + regressão logística | 0,765 | 0,770 | 0,759 |
| LLM sem RAG | 0,760 | 0,913 | 0,652 |
| LLM com RAG (E5, k = 5) | 0,817 | 0,807 | 0,827 |

O ganho do RAG é de 5,6 pontos, abaixo do critério de 6. Fonte:
`outputs/tables/llm_validation_k5_e5_dense.json`.

Experimento 2, ironia, 200 respostas (66 irônicas), mesmo LLM:

| Sistema | F1 irônico com a postagem | F1 irônico sem a postagem |
|---|---|---|
| LLM sem RAG | 0,519 | 0,521 |
| LLM com RAG (E5, k = 5) | 0,480 | 0,492 |

Marcar tudo como irônico daria 0,496: o LLM quase não supera essa referência e o RAG
não ajudou. Fonte: `outputs/tables/irony_validation_k.json`.

## Componentes prontos

- Auditoria, partições congeladas e controles de vazamento dos dois conjuntos.
- Baseline TF-IDF, LLM local em 4 bits, recuperação densa, por palavras e híbrida.
- Execuções retomáveis, com configuração, hashes e registro de acesso ao teste.
- Análise pareada com intervalos de confiança por publicação.
- Anotação de sarcasmo da validação: 11 sarcásticos, 56 incertos, 639 não sarcásticos.
- Serviço FastAPI local para demonstração.

## Etapas seguintes

Teste final de ofensividade, leitura das ofensas que o detector de palavras perde, análise
de erros, tabelas e figuras, texto do TCC e apresentação.
