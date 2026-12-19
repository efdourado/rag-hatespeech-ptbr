# Estado do projeto

Atualizado em 19 de dezembro de 2026. As decisões, com data e motivo, estão em
`12_decisoes.md`; o desenho dos experimentos, em `15_plano_experimentos_finais.md`.

## Objetivo e pergunta

Avaliar que contexto ajuda mais um LLM a reconhecer ofensas em português brasileiro: exemplos
já julgados ou a explicação de uma palavra nova. A comparação principal continua sendo o mesmo
LLM com e sem RAG.
O estudo de ironia com o MultiPICo em português parou na validação, porque trata de conversas
gerais e não de ofensas. O resultado dele entra como apoio à parte de sarcasmo.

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

## O que foi testado na validação

| Sistema | Ofensas achadas (353) | 3 anotadores concordam (203) | Só 2 marcaram (150) | Enganos (353) |
|---|---|---|---|---|
| LLM sem exemplos | 65% | 74% | 53% | 6% |
| LLM com 5 exemplos sorteados | 83% | 87% | 77% | 20% |
| LLM com 5 exemplos parecidos (RAG) | 83% | 86% | 79% | 20% |

Engano é um comentário normal marcado como ofensa.

- Ver exemplos julgados ajuda, e ajuda mais onde as pessoas discordam.
- Escolher os exemplos pela busca não superou o sorteio: F1 de 0,817 contra 0,818.
- Palavra inventada no lugar do xingamento, 91 trocas: 76% sem explicação, 96% com 5 exemplos,
  100% com a explicação certa e 71% com a explicação trocada.
- Com uma pessoa decidindo quando RAG e TF-IDF discordam: 95% achadas, 5% de enganos e 32%
  dos comentários lidos. A conta supõe que ela sempre acerta.

## Resultado do teste final

Os resultados foram abertos e o método não muda mais. Números completos em `12_decisoes.md`,
na entrada "Resultado do teste final".

- Exemplos acham mais ofensas (79% para 89%), mas aumentam os enganos (3% para 15%). O F1 quase
  não mudou, e o critério de 6 pontos não foi atingido.
- Exemplos parecidos e sorteados empataram. Os *rationales* não fizeram diferença.
- A explicação da palavra nova levou a 100% das ofensas, contra 91% com exemplos e 87% sem nada.
  Em troca, a IA marcou 79 de 130 frases que só citavam a palavra.
- Com uma pessoa decidindo a dúvida: 96% achadas, 4% de enganos, 24% dos comentários lidos.
- Explicar também quando a palavra não ofende baixou os enganos de 77 para 60 em 130 frases. A meta
  era a metade, então não funcionou pela regra escrita antes.
- Li 50 erros do RAG. Nas ofensas perdidas, predomina a crítica dura ou acusação, sem xingamento
  (15 de 25). Nos enganos, mais da metade não tinha nada de ofensivo (14 de 25).

A apresentação está em `apresentacao/apresentacao.pdf`, com todos os resultados e uma tabela
de perguntas e respostas na página 23.

## Etapas seguintes

1. Escrever o texto.
