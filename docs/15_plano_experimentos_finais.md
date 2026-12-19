# Plano dos experimentos finais

Versão de 19 de dezembro de 2026. O Experimento 1 e o critério de 6 pontos são de 18 de
dezembro e não mudaram. As mudanças e os motivos estão em `12_decisoes.md`.

**O que já foi visto:** tudo da validação. **O que não foi visto:** nenhum resultado do
teste. Na partição de teste, contei apenas em quantos comentários cada xingamento aparece,
para escolher as palavras do Experimento 3.

## Posição e pergunta

**Posição:** dar o contexto certo na hora ajuda a IA a reconhecer ofensas em português, sem
precisar treiná-la de novo.

**Pergunta:** que contexto ajuda mais, exemplos já julgados ou a explicação da palavra?

| Tópico | O que entra | De onde vem |
|---|---|---|
| 1. Problema | por que é difícil, por que em português, o que já foi feito | revisão da literatura |
| 2. Exemplos | IA sozinha, 5 sorteados e 5 parecidos | Experimento 1 |
| 3. Explicação | palavra nova com e sem explicação | Experimento 3 |
| 4. Uso prático | uma pessoa decide os casos de dúvida | Experimento 1, sem rodar a IA de novo |
| 5. Limites e futuro | até onde os resultados valem e o que eles abrem | todos |

Uma ideia nova só entra se couber em um destes tópicos. Fora deles, vai para trabalhos futuros.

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

**Condição acrescentada antes de abrir o teste:** 5 exemplos sorteados do treino, para saber
se o ganho vem da busca ou de ver exemplos.

## Experimento 3 — Palavra nova

**Pergunta:** quando a IA não conhece uma palavra, uma linha de explicação basta? Ela ajuda
mais do que exemplos?

**Comentários:** as ofensas do teste que têm um dos xingamentos abaixo. O xingamento dá
lugar a uma palavra inventada, no mesmo gênero e número. Nenhum comentário é escolhido à mão.

| Xingamentos | Trocas no teste |
|---|---|
| Os 6 do piloto: bandido, canalha, lixo, ladrão, ridículo, traíra | 51 |
| 7 que não entraram no piloto: vagabundo, corrupto, hipócrita, nojento, idiota, imbecil, mentiroso | 76 |

São 127 trocas em 109 comentários de 4 publicações. Com esse tamanho, uma vantagem pequena sobre
os exemplos pode não ficar clara.

**O que a IA recebe:**

1. nada;
2. 5 exemplos parecidos, sem a palavra nova;
3. só a explicação;
4. a explicação e 4 exemplos parecidos.

O TF-IDF com regressão logística, treinado sem a palavra, lê os mesmos comentários. Modelo,
prompt e k são os do Experimento 1.

**O sistema procura a explicação sozinho.** As 13 explicações ficam juntas em um glossário, e
a ficha entra quando a palavra aparece no comentário, em qualquer gênero ou número. Relato em
quantos casos a ficha certa foi achada, por palavra e pela busca por significado.

**Usos inofensivos:** 10 frases que só citam a palavra, como "o que quer dizer quelbo?",
repetidas com as 13 palavras. Cada uma é lida sem explicação, com explicação e com o
xingamento original, que a IA já conhece.

**Lista fechada:** revisei as palavras inventadas, as explicações e as frases antes de rodar.
Elas estão em `prompts/new_words_v1.json` e não mudam mais.

**Critérios:**

- A explicação **funciona** se achar ao menos 6 pontos a mais de ofensas do que a IA sozinha.
- Ela **ganha dos exemplos** só se o IC 95% da diferença ficar todo acima de zero. Se não
  ficar, é empate.
- Nos usos inofensivos, comparo os enganos com os que a IA já comete no xingamento original.

IC 95% por reamostragem de comentários, porque um comentário pode ter mais de uma troca.
Relato o total, os 6 xingamentos do piloto e os 7 novos em separado.
Resposta sem rótulo conta como não marcada.

**Acusação e xingamento:** "bandido", "ladrão" e "corrupto" acusam de crime e podem se referir
a um fato. O trabalho não julga se a acusação é verdadeira, só se o comentário ofende segundo
quem anotou. Por isso relato também em separado as 47 trocas dessas três palavras e as 80 das
outras dez.

## Experimento 3b — Explicação com os dois lados

Decidido **depois** de abrir o teste. No Experimento 3, a explicação achou todas as ofensas, mas
a IA marcou 79 de 130 frases que só citavam a palavra.

**Pergunta:** dizer também quando a palavra não ofende reduz os enganos sem perder ofensas?

**O que muda:** só o final da explicação. "É um insulto." passa a ser "É um insulto quando ataca
alguém. Quem só cita a palavra não está ofendendo."

**O que a IA lê:** as mesmas 127 trocas do Experimento 3 e 10 frases inofensivas novas, que não
foram usadas antes, repetidas com as 13 palavras. Cada frase é lida sem explicação, com a
explicação antiga, com a nova e com o xingamento original. Material fechado em
`prompts/new_words_two_sides_v1.json`.

**Regra, escrita antes de rodar:** funciona se os enganos caírem pelo menos pela metade, em
relação à explicação antiga nas mesmas frases, e se as ofensas achadas não caírem mais de 6
pontos. Se não funcionar, vira limite. Não há segunda tentativa com outro texto.

**Limite:** as ofensas já tinham sido lidas com a explicação antiga, e as frases são poucas e
inventadas. O resultado é mais fraco do que o dos experimentos planejados antes.

**Resultado:** não funcionou pela regra. Os números estão em `12_decisoes.md`.

## Análise final

Sobre o teste inteiro, com a IA sozinha, 5 sorteados e 5 parecidos:

1. **Exemplos ajudam?** F1 ofensivo e critério de 6 pontos. No texto e na apresentação, uso
   também ofensas achadas (revocação) e enganos (normais marcados como ofensa).
2. **A busca faz diferença?** Parecidos − sorteados, com IC 95%. Sem diferença clara, digo
   que o ganho vem de ver exemplos.
3. **Os *rationales* ajudam?** RAG com e sem *rationales*.
4. **A IA erra mais onde as pessoas discordam?** Ofensas achadas quando os 3 anotadores do
   HateBR concordam e quando só 2 marcaram ofensa.
5. **Dá para usar com uma pessoa?** Quando o RAG e o TF-IDF discordam, uma pessoa decide.
   Relato ofensas achadas, enganos e quanto ela lê. A conta supõe que a pessoa acerta, então
   a comparação justa é com ler a mesma quantidade ao acaso. Mostro também o voto da maioria
   entre IA sozinha, RAG e TF-IDF.
6. **Onde o sistema ainda erra?** Leio 50 erros do RAG sorteados, 25 ofensas perdidas e 25
   enganos, e agrupo em poucos tipos.

A regra da pergunta 5 foi escolhida na validação, depois de comparar algumas. Só o teste diz
se ela se mantém.

## Ordem

1. Revisar a lista do Experimento 3 e rodar.
2. Abrir todos os resultados do teste de uma vez.
3. Ler os erros.
4. Trocar os números da apresentação e escrever o texto.

Resultado contrário à posição também é relatado. Se a explicação não ganhar dos exemplos, a
conclusão muda.

## Análise qualitativa

Os 11 casos sarcásticos da validação do HateBRXplain serão discutidos como exemplos,
sem inferência estatística.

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

**No texto:** um parágrafo. Foi feito na validação, o RAG não ajudou e o tema saiu.
