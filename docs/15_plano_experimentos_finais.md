# Plano dos experimentos finais — 18 de dezembro de 2026

Escrito antes de qualquer resultado das etapas marcadas como futuras. Mudanças
posteriores devem ser registradas em `12_decisoes.md`, com data e motivo.

## Experimento 1 — Ofensividade (HateBRXplain), principal

**Pergunta:** RAG melhora o F1 ofensivo do mesmo LLM sem recuperação?

Já visto na validação quando escrevi este plano: sem RAG 0,760; RAG com k = 3: 0,798;
com k = 5: 0,800. O resultado de k = 10 ainda não era conhecido.

Melhorias permitidas, todas na validação e nenhuma além destas:

1. k em {3, 5, 10} com o modelo de embeddings atual. Escolhe-se o maior F1 de `rag`.
2. Com o k escolhido, trocar a recuperação por:
   a. `multilingual-e5-base` (família citada no PCC);
   b. BM25, busca por palavras;
   c. híbrida: fusão de postos recíprocos (constante 60) de (a) e (b).
3. Fica a configuração com maior F1 de `rag`. Empate até 0,1 ponto: a mais simples.

LLM, prompt e temperatura não mudam. Todas as tentativas serão relatadas, inclusive
as piores. Escolher o melhor entre seis torna o valor da validação otimista; só o
teste mede o ganho.

**Teste (686 itens, uma vez):** sem RAG, RAG e RAG sem rationales, mais TF-IDF e
voto dos vizinhos. Comparação principal: RAG − sem RAG.

**Critério:** RAG é útil se ganhar ao menos 6 pontos de F1.
Relatar também IC 95% por publicação, por item e sem a maior publicação.

## Experimento 2 — Ironia (MultiPICo, português), encerrado na validação

O teste foi cancelado antes de qualquer predição: ironia em conversas gerais foge do tema
(`12_decisoes.md`). O desenho original fica registrado abaixo.

**Pergunta:** com casos irônicos suficientes, RAG e o contexto da conversa melhoram
a detecção de ironia pelo mesmo LLM?

**Dados:** Casola et al. (ACL 2024), CC BY 4.0. Rótulo = maioria dos anotadores;
empates excluídos. Manifesto: `data/processed/multipico_split_manifest.csv`.

| Parte | Itens | Irônicos | Uso |
|---|---|---|---|
| Base do RAG | 1.177 | 378 | 243 brasileiros e 934 europeus |
| Validação | 200 | 66 | conferir prompt e escolher k em {3, 5, 10} |
| Teste | 500 | 176 | uma única avaliação, só itens brasileiros |

**Condições (2 × 2):** com e sem postagem original; com e sem RAG. Sem postagem,
ela também não aparece nos exemplos nem na busca. A recuperação segue a vencedora
do Experimento 1, reconstruída sobre esta base.

**Comparações:** principal, RAG − sem RAG, ambos com postagem; secundária, com −
sem postagem, ambos sem RAG. Métrica principal: F1 da classe irônica. Também
macro-F1, precisão, revocação e matriz de confusão. IC 95% por reamostragem de
postagens. Mesmo critério de 6 pontos.

**Sensibilidade:** só itens com ao menos 75% de concordância.

**Limitações:**

- ironia é mais ampla que sarcasmo; os temas são gerais, não discurso de ódio;
- os itens brasileiros foram julgados por pessoas do Brasil e de Portugal, em
  partes quase iguais, e quase todas moram fora do Brasil;
- a maior parte da base de recuperação está em português europeu;
- a concordância entre anotadores é baixa, o que limita o desempenho alcançável;
- as contagens de rótulos do conjunto inteiro foram vistas antes da divisão; textos
  e predições do teste não orientaram escolhas. Oito pares sorteados do conjunto
  foram lidos na inspeção inicial e podem incluir itens do teste.

## Análise final

Fixada antes dos testes. O foco do trabalho é a ofensividade em português brasileiro;
a análise responde a quatro perguntas úteis para quem faz moderação:

1. **RAG ajuda?** Diferença de F1 ofensivo entre RAG e o mesmo LLM sem recuperação.
2. **O que muda na prática?** A cada 100 comentários ofensivos, quantos deixam de ser
   perdidos; a cada 100 não ofensivos, quantos alarmes falsos aparecem.
3. **Os *rationales* ajudam?** RAG com e sem *rationales*, e leitura de uma amostra
   das justificativas geradas.
4. **Onde o sistema ainda erra?** Leitura de uma amostra sorteada dos erros, agrupados
   em poucos tipos, com exemplos.

As perguntas 1 e 2 e a parte numérica da 3 usam o teste inteiro. O estudo de ironia entra
como um parágrafo: foi feito na validação, o RAG não ajudou e o tema saiu do trabalho.

## Análise qualitativa

Os 11 casos sarcásticos da validação do HateBRXplain serão discutidos como exemplos,
sem inferência estatística.
