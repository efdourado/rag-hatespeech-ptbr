# Registro de decisões

## Histórico anterior ao PCC final (contexto, não lista de tarefas)

As pendências abaixo foram levantadas durante a revisão do PCC, antes da
versão final. A versão de 22 de julho de 2026 confirmou que os pontos
metodológicos centrais foram incorporados; a lista fica aqui só como
contexto histórico de como o tema evoluiu até ser aprovado.

- Corrigir a tabela que apresentava `Ofensivo / Sarcasmo` como uma única classe.
- Explicar que os *rationales* justificam ofensividade.
- Alinhar título, resumo, objetivo e saída: o texto alternava entre detectar
  sarcasmo, detectar ódio e classificar ofensividade em casos sarcásticos.
- Incluir protocolo do rótulo de sarcasmo e tratamento de incerteza.
- Definir como os casos sarcásticos seriam selecionados para avaliação.
- Impedir indexação de itens do teste na base RAG.
- Especificar baselines, ablações, métricas por estrato e análise estatística.
- Tratar LangChain/Pinecone como decisões de implementação, sujeitas a revisão.
- Padronizar `sarcasmo`/`ironia` conforme a definição operacional.
- Revisar objetivos específicos e a caracterização da revisão da literatura.
- Conferir números, resultados e referências nas fontes primárias.

Para o mapeamento atualizado entre o que o PCC promete e o que o projeto
efetivamente implementa, ver [13_guia_escrita_tcc.md](13_guia_escrita_tcc.md).

## 2026-07-20 — Nome do projeto

- Decisão: usar `rag-hatespeech-ptbr`.
- Motivo: nome que escolhi para o repositório em `github.com/efdourado`.

## 2026-07-20 — Separação entre ofensividade e sarcasmo

- Status: consolidada na versão final do PCC de 22 de julho de 2026.
- Decisão: tratar ofensividade como alvo e sarcasmo como estrato de avaliação.
- Motivo: HateBRXplain fornece rótulos e *rationales* de ofensividade, não rótulos
  verdadeiros de sarcasmo.

## 2026-07-20 — Dependências de RAG

- Decisão: adiar LangChain, Pinecone e clientes de LLM.
- Motivo: primeiro será auditado o dataset e congelado o protocolo.

## 2026-07-22 — Ordem de implementação no TCC

- Decisão: concluir aquisição, contrato, auditoria, identificação e divisão dos
  dados antes de implementar embeddings, Pinecone, LangChain, FastAPI ou LLM.
- Motivo: a divisão define quais exemplos podem entrar no índice RAG e evita
  vazamento experimental; escolhas de infraestrutura não devem anteceder a
  validação do corpus.

## 2026-07-22 — Imutabilidade dos dados brutos

- Decisão: preservar o arquivo oficial em `data/raw/` sem alterações e produzir
  quaisquer correções somente em `data/interim/` ou `data/processed/`.
- Motivo: garantir rastreabilidade, reprodutibilidade e comparação com a fonte.

## 2026-08-04 — Fonte e versão do HateBRXplain

- Decisão: usar `dataset/HateBRXplain.csv` do repositório mantido por Francielle
  Vargas, fixado na revisão `0ac05461f17c4d7b7655fbee0391ec325e61a83b`.
- Integridade: SHA-256
  `dd2b669ab8c055805b4813b2628961d951273577fc637039f5eec1238cc9f8bb`.
- Licença adotada: CC BY-NC 4.0, conforme o repositório de origem.
- Motivo: a versão consolidada possui IDs, nomes de coluna estáveis, links das
  publicações para as duas classes e uma declaração explícita de licença.

## 2026-08-04 — Resultado da auditoria inicial

- Resultado: aprovado em todos os controles automatizados.
- Evidências agregadas: 7.000 registros e IDs únicos; 3.500 itens por classe;
  nenhum comentário duplicado exato ou após normalização comparativa; dois
  *rationales* presentes nos 3.500 itens ofensivos e ausentes nos não ofensivos.
- Publicações de origem: 85 valores distintos de `link_post`, dos quais 53
  aparecem nas duas classes.
- Artefato: `outputs/tables/dataset_audit.json`.

## 2026-08-04 — Divisão agrupada e congelada

- Decisão: manter todos os comentários do mesmo `link_post` canônico na mesma
  partição, mesmo que isso impeça uma proporção exatamente igual a 80/10/10.
- Método: `StratifiedGroupKFold` com 10 folds, embaralhamento, semente 42 e
  scikit-learn 1.9.0; fold 0 reservado para teste, fold 7 para validação e os
  demais para treino.
- Resultado: treino com 5.608 itens (2.804 por classe), validação com 706 (353 por
  classe) e teste com 686 (343 por classe).
- Isolamento: 67 publicações no treino, 6 na validação e 12 no teste, sem
  sobreposição de IDs, publicações ou comentários normalizados.
- Manifesto: `data/processed/split_manifest.csv`, contendo apenas `id`,
  `fold` e `split`; SHA-256
  `6a7212fbb42c26fc8e9c8f1ef3fe391fb9f651d5c14820fc3e2b521002208033`.
- Política RAG: somente IDs marcados como `train` podem ser indexados ou
  recuperados como contexto.
- Motivo: reduzir vazamento temático entre comentários associados à mesma
  publicação, ainda que a divisão deixe de ser diretamente comparável à divisão
  por item usada no artigo original.

## 2026-08-04 — Limitação de concentração por publicação

- Constatação: o maior `link_post` representa 35,6% da validação e 45,9% do teste;
  os três maiores representam, respectivamente, 87,5% e 73,9%.
- Consequência: comentários de uma mesma publicação não serão tratados como
  observações estatisticamente independentes.
- Decisão analítica: intervalos e comparações pareadas devem reamostrar por
  `link_post`; também será reportada uma análise de sensibilidade sem a maior
  publicação do teste.
- Regra: os folds não poderão ser trocados após observar resultados de modelos.

## 2026-08-04 — Piloto de anotação fora do teste

- Decisão: calibrar o guia de sarcasmo com 100 itens da validação, balanceados por
  ofensividade, e congelar o guia antes da anotação do teste.
- Motivo: impedir que decisões de anotação sejam ajustadas após examinar o conjunto
  destinado à avaliação final.

## 2026-08-15 — Baseline determinístico

- Decisão: implementar o primeiro baseline de "O que vem depois"
  (10_plano_dados.md) como TF-IDF (uni+bigramas, `min_df=2`,
  `sublinear_tf=True`, acentos preservados) + regressão logística
  (`class_weight="balanced"`, semente 42), ambos do scikit-learn já
  presente nas dependências do projeto.
- Motivo: fornece um piso de comparação determinístico, sem custo de API e
  sem depender de decisões ainda em aberto na época (provedor de
  LLM/embeddings), respondendo diretamente ao objetivo específico "analisar
  as limitações de classificadores textuais diante de comentários curtos,
  sarcásticos e ambíguos" do PCC (1.5.2).
- Resultado na validação (706 itens, 5.608 de treino): F1 da classe
  ofensiva = 0,7646; precisão = 0,7701; revocação = 0,7592; macro-F1 =
  0,7663. Matriz de confusão `[[273, 80], [85, 268]]` (linhas/colunas na
  ordem `[não ofensivo, ofensivo]`).
- Artefatos: `outputs/tables/baseline_validation.json` (versionado);
  registro bruto individual em `outputs/experiments/` (não versionado, por
  `.gitignore`).
- Não avaliado no teste. Ver decisão seguinte.

## 2026-08-15 — Política de execução única no conjunto de teste

- Decisão: `scripts/run_baseline.py` (e qualquer script de avaliação
  futuro que seguir o mesmo padrão) só avalia no split de teste se o
  usuário passar `--confirm-final-test-run` explicitamente; toda execução
  no teste é acrescentada a `outputs/experiments/test_evaluations_ledger.jsonl`.
- Motivo: o protocolo de pesquisa prevê "execução única da avaliação final
  no teste" (9_protocolo_pesquisa.md); um mecanismo apenas documental
  é fácil de esquecer ao rodar um script rapidamente. O bloqueio técnico
  torna o descumprimento visível e deliberado, não acidental.
- Consequência prática: o baseline determinístico não foi avaliado no
  teste, de propósito — a avaliação no teste deve esperar
  até que o baseline de LLM e o RAG estejam prontos, para que todos os
  modelos sejam comparados no teste em uma única rodada final, conforme o
  protocolo.

## 2026-08-15 — Provedor de LLM: Gemini

- Decisão: usar a API do Gemini (Google) como provedor de LLM para os
  experimentos de classificação com e sem RAG, e considerar o modelo de
  embeddings da própria Gemini API para a etapa de recuperação.
- Motivo: acesso pela minha assinatura paga (Google AI Pro, plano
  estudante).
- Ressalva verificada por pesquisa: a assinatura de consumo (app/AI
  Studio) é um produto separado da cobrança por chamada da API
  programática — a API do Gemini tem camada gratuita própria (sem
  cartão), com limites de taxa por modelo. Plano: iniciar os experimentos
  na camada gratuita da API; só habilitar faturamento (Cloud Billing) se
  os limites de taxa da camada gratuita não comportarem a escala do
  projeto (706 itens de validação, 686 de teste, mais os exemplos
  recuperados por chamada). Confirmar limites atuais do modelo escolhido
  em ai.google.dev antes de rodar em lote.
- Fontes: [Billing — Gemini API](https://ai.google.dev/gemini-api/docs/billing),
  [Google AI Plans — Gemini API](https://ai.google.dev/gemini-api/docs/google-ai-plans).

## 2026-08-15 — Banco vetorial: tentar Pinecone primeiro

- Decisão: implementar a indexação com Pinecone como primeira tentativa;
  se surgir algum obstáculo real (custo inesperado, limite de conta,
  complexidade desproporcional), substituir por uma implementação local
  (`numpy`/`scikit-learn`, similaridade de cosseno em memória) e registrar
  a justificativa de que os resultados seriam equivalentes.
- Motivo: o plano gratuito do Pinecone comporta o projeto sem aperto — 2
  GB de armazenamento, até 300 mil vetores, 2 milhões de unidades de
  escrita e 1 milhão de unidades de leitura por mês, sem cartão de
  crédito. O treino tem 5.608 itens, muito abaixo de qualquer um desses
  limites. Além disso, a ferramenta tem valor de aprendizado para além
  deste TCC.
- Base da equivalência, caso seja necessário migrar para local: com
  apenas 5.608 vetores candidatos, busca exaustiva local e busca do
  Pinecone devem retornar os mesmos vizinhos mais próximos — a escolha
  entre as duas é de engenharia, não de resultado científico.
- Fontes: [Pinecone Database limits](https://docs.pinecone.io/reference/api/database-limits),
  [Free plan gets 3x more capacity with serverless upgrade](https://www.pinecone.io/blog/serverless-free/).

## 2026-08-15 — Orquestração: tentar LangChain primeiro

- Decisão: mesma lógica do banco vetorial — tentar LangChain para
  orquestrar recuperação + *prompt* + geração; se a abstração atrapalhar
  mais do que ajudar (dificultar explicar o fluxo exato na defesa, ou
  exigir contornos complicados), substituir por chamadas diretas à API
  com código próprio, justificando a troca pela equivalência de
  resultado.
- Motivo: diferente do Pinecone, custo não é o fator limitante aqui —
  LangChain é gratuito e de código aberto. O critério de troca é
  complexidade/organização, não dinheiro. Testar a ferramenta mais usada
  do mercado tem valor além deste TCC.

## 2026-08-15 — Incluir FastAPI no escopo

- Decisão: manter o serviço FastAPI descrito no PCC no escopo do TCC,
  implementado depois que o pipeline de experimentos (RAG completo)
  estiver funcionando.
- Motivo: há tempo disponível no cronograma restante para essa camada, e
  ela é útil como demonstração na defesa.

## 2026-08-15 — Esclarecimento do rótulo de sarcasmo `incerto`

- Esclarecimento: o rótulo `2` (incerto) em 11_diretrizes_anotacao.md não
  é uma terceira categoria semântica de sarcasmo — é o registro de que
  quem está anotando não tem, a partir do texto disponível, contexto
  suficiente para decidir com confiança entre sarcástico (1) e não
  sarcástico (0). É sobre a limitação da informação disponível, não sobre
  um tipo diferente de sarcasmo.
- Ponto de atenção: a anotação humana precisa continuar independente da
  previsão do classificador (já registrado em "Não fazer" de
  11_diretrizes_anotacao.md). Raciocinar "se o modelo com contexto não vai
  identificar como sarcasmo, eu também não identificaria, pelo mesmo
  motivo de falta de contexto" é uma intuição plausível sobre por que dois
  julgamentos poderiam coincidir, mas o rótulo humano deve continuar
  sendo produzido a partir da leitura direta do comentário (e do contexto
  realmente disponível a quem anota), nunca a partir de uma expectativa
  sobre a resposta do modelo.

## 2026-08-15 — Segundo anotador humano disponível

- Decisão: um amigo vai colaborar como segundo anotador para uma
  amostra da anotação de sarcasmo, permitindo calcular Cohen's kappa.

## 2026-08-15 — Proposta de magnitude para a hipótese quantitativa

- Proposta: usando o tamanho do conjunto de teste já congelado (686
  itens, 343 por classe) e um cálculo de poder padrão para diferença de
  duas proporções (α = 0,05 bicaudal, poder = 80%, ambas as proporções em
  torno de 0,76 — âncora no F1 do baseline determinístico), a diferença
  mínima detectável é de aproximadamente 6 a 7 pontos percentuais,
  tratando o desenho como amostras independentes. Como o desenho real é
  pareado (o mesmo item de teste avaliado por dois modelos), um teste
  pareado (ex.: McNemar) tende a detectar diferenças menores que essa com
  o mesmo tamanho de amostra — o valor acima é um teto conservador, não
  uma estimativa precisa.
- Status: valor de referência. O critério final, de 6 pontos, foi fixado em
  2026-12-18, antes de qualquer avaliação no teste.
- Motivo de propor agora: definir o critério antes de olhar o resultado
  do teste evita que o critério de sucesso seja ajustado depois de ver o
  número, o que enfraqueceria qualquer alegação de melhoria.

## 2026-08-15 — Direção aceita para a análise de explicabilidade

- Decisão: a contribuição das justificativas recuperadas (objetivo
  específico 5 do PCC) será avaliada, pelo menos em parte, por um
  formulário/interface simples que coleta opiniões de um grupo de pessoas
  (colegas e amigos) sobre a qualidade das justificativas geradas,
  com banco de dados (Postgres) e hospedagem gratuita (ex.: Vercel).
- Status: direção de desenho aceita; implementação adiada até existirem
  justificativas reais geradas pelo RAG para avaliar.

## 2026-08-15 — Fixação de versão do pandas adiada para o fim

- Decisão: manter `pandas>=2.2,<3` por enquanto; fixar a versão exata
  usada (hoje, 2.3.3) só na rodada final de experimentos que for para o
  TCC, já que o projeto não deve ser retomado depois da entrega.
- Motivo: não há necessidade prática agora; fixar cedo demais só custa
  ter que atualizar a restrição toda vez que o ambiente for recriado
  durante o desenvolvimento.

## 2026-08-15 — Versionar o manifesto de split

- Decisão: `data/processed/split_manifest.csv` passa a ser versionado no
  Git. Critério geral adotado: versionar todo artefato que não seja
  grande e que tenha valor para quem for revisar ou reproduzir o projeto
  sem rodar o pipeline inteiro.
- Motivo: o arquivo tem ~92 KB, contém apenas `id`, `fold` e `split`
  (nenhum texto de comentário), e permite conferir a partição sem rodar
  `scripts/create_splits.py`.
- Ação: `.gitignore` ajustado para manter a exclusão de
  `data/processed/*` em geral, com uma exceção explícita para este
  arquivo.

## 2026-08-15 — Confirmação sobre citar exemplos individuais do dataset

- Verificação feita: o README oficial do HateBR
  (`franciellevargas/HateBR`, que também hospeda o HateBRXplain) confirma
  a licença CC BY-NC 4.0 e declara explicitamente: "This dataset contains
  hateful and offensive content and is intended for research purposes
  only. Commercial use is not permitted." Não há, no README, nenhuma
  cláusula proibindo especificamente a citação de exemplos individuais em
  trabalhos acadêmicos.
- Conclusão informada (não é parecer jurídico): um TCC é uso não
  comercial por definição, e a CC BY-NC 4.0 permite explicitamente
  compartilhar e adaptar o material para fins não comerciais, com
  atribuição. Citar um pequeno número de exemplos ilustrativos, sempre
  com atribuição à fonte (VARGAS et al., 2022; SALLES; VARGAS;
  BENEVENUTO, 2025), segue a prática já estabelecida na área — o próprio
  HateXplain (MATHEW et al., 2021), citado no PCC, publica exemplos
  individuais do seu corpus.
- Decisão: citar exemplos individuais no TCC é permitido dentro dos
  termos da licença, com atribuição. Manter o número de exemplos citados
  pequeno e sempre com a citação da fonte, não apenas "extraído do
  dataset".
- Fontes: [franciellevargas/HateBR](https://github.com/franciellevargas/HateBR),
  [HateBR/README.md](https://github.com/franciellevargas/HateBR/blob/main/README.md).

## 2026-08-15 — Ferramenta de preparação do piloto de sarcasmo

- Decisão: implementar `scripts/prepare_sarcasm_pilot.py` para sortear os
  100 itens do piloto (50 por classe de ofensividade, só do split de
  validação, semente 42) e gerar duas planilhas `.xlsx` prontas para
  anotação manual: uma com os 100 itens (para mim) e uma com um
  subconjunto de ~15 itens (para o segundo anotador), além de um relatório
  agregado sem texto em `outputs/tables/sarcasm_pilot_audit.json`.
- Motivo: facilitar o início da anotação manual. Uma
  ferramenta que sorteia a amostra corretamente (sem vazar itens de
  teste, sem expor `offensive_label`, de forma determinística e
  reprodutível) e entrega o resultado em formato de planilha comum reduz
  o atrito de começar, sem substituir o julgamento humano em nenhuma
  decisão de rótulo.
- Execução real: rodado contra o dataset local. Resultado:
  100 itens no piloto (50/50), 15 no subconjunto do segundo anotador,
  ambos amostrados exclusivamente do split `validation`. Reexecutado uma
  segunda vez para confirmar reprodutibilidade — relatório agregado saiu
  byte-idêntico.
- Escopo do que a ferramenta faz e não faz: só sorteia a amostra e
  formata as planilhas. Não anota nada, não sugere rótulos (nenhuma
  pré-anotação por IA está implementada), e não calcula concordância
  entre anotadores — isso fica para uma etapa futura, depois que as
  planilhas estiverem preenchidas.
- Artefatos locais (não versionados, contêm texto de comentários):
  `data/annotations/sarcasm_pilot.xlsx`,
  `data/annotations/sarcasm_pilot_second_annotator.xlsx`.

## 2026-08-15 — Resultado real do piloto de sarcasmo e risco de poder estatístico

- Resultado observado (planilha principal, 100 itens da validação): 84
  `0` (não sarcástico), 15 `2` (incerto), 1 `1` (sarcástico). Segundo
  anotador (15 itens, subconjunto dos mesmos 100): 13 `0`, 2 `1`, 0 `2`.
  Concordância exata nos 15 itens em comum: 80% (12/15); Cohen's kappa:
  0,196 — baixo apesar da concordância bruta alta, efeito esperado quando
  a distribuição é muito desbalanceada (poucos casos fora de `0`).
  Calculado por `scripts/check_annotation_agreement.py`, registrado em
  `outputs/tables/sarcasm_annotation_agreement.json`.
- Constatação: taxa de sarcasmo claramente identificado é baixa
  (~1% na amostra). Coerente com a natureza do corpus — os comentários do
  HateBRXplain (auditados desde 2026-08-04) são majoritariamente ofensa
  direta ("lixo", "comunista safada", "vagabunda"), não ironia. Se essa
  taxa se mantiver no teste (686 itens), o estrato sarcástico teria da
  ordem de poucas unidades a poucas dezenas de itens — pouco poder
  estatístico para uma comparação quantitativa de F1 por estrato.
- O que isso NÃO afeta: o experimento principal (RAG vs. Gemini sem RAG,
  nos 686 itens do teste, sobre `offensive_label`) independe da taxa de
  sarcasmo — o índice RAG é construído a partir de ofensividade no
  treino, nunca de rótulos de sarcasmo. Só a análise secundária
  ("melhora mais nos casos sarcásticos?") está em risco de ficar
  subdimensionada.
- Decisão: ampliar a amostra de calibração dentro da validação antes de
  decidir qualquer mudança de escopo — sorteio aleatório balanceado por
  ofensividade do restante do split (nunca curadoria manual de itens
  "que parecem sarcásticos", e nunca usando os *rationales* de
  ofensividade como pista, pelo mesmo motivo de sempre: eles justificam
  ofensividade, não sarcasmo). Implementado em
  `scripts/expand_sarcasm_sample.py`.
- Execução real: gerado um segundo lote com os 606 itens restantes da
  validação (303 por classe — todo o restante do split, já que decidi
  anotar bem mais que os 100 iniciais),
  excluindo os 100 já em circulação. Verificado que nenhum id do novo
  lote pertence a treino ou teste, e que a execução é reprodutível
  (relatório byte-idêntico ao reexecutar). Artefato local (não
  versionado): `data/annotations/sarcasm_pilot_batch2.xlsx`. Relatório
  agregado (sem texto): `outputs/tables/sarcasm_sample_expansion_audit.json`.
- Consequência possível: se a taxa de sarcasmo
  continuar baixa mesmo com a amostra ampliada, o objetivo específico 5
  do PCC ("melhora... especialmente em comentários sarcásticos") pode
  precisar ser reportado como análise qualitativa/exploratória dos casos
  encontrados, em vez de comparação estatística de F1 por estrato.

## 2026-08-15 — Anotação de calibração solo + checagem de confiabilidade com múltiplos verificadores

- Decisão: em vez de distribuir pedaços exclusivos dos 606 itens do
  `batch2` entre vários amigos, anoto tudo sozinho. Motivo:
  distribuir pedaços não sobrepostos entre pessoas não treinadas
  reproduz (e pode piorar) o mesmo problema já visto no primeiro
  segundo anotador — cada pessoa aplica o guia à sua maneira, sem
  nenhuma checagem cruzada possível na maior parte dos itens.
- Decisão complementar: em vez de mais volume, ampliar a *confiabilidade*
  do que já foi anotado. Implementado
  `scripts/prepare_reliability_check.py`: sorteia um subconjunto (30
  itens, semente 44) do que já rotulei, exclui os 15 itens já
  checados pelo primeiro segundo anotador, e gera cópias idênticas e em
  branco — uma por verificador — para pessoas diferentes julgarem
  independentemente os mesmos itens. Não é anotação nova: mede o quanto
  o meu critério se sustenta com outras pessoas olhando o mesmo
  comentário.
- Implementado também `scripts/check_multi_rater_agreement.py` /
  `compute_multi_rater_agreement()`: kappa par a par (eu vs. cada
  verificador, reaproveitando `compute_agreement`) e, com 2+
  verificadores respondidos, Fleiss' kappa conjunto (implementado à mão,
  sem dependência nova, validado por dois casos calculados manualmente:
  concordância perfeita → 1,0; um caso com discordância → 0,3078, ambos
  cobertos por teste).
- Execução real: gerados `sarcasm_reliability_check_1.xlsx`, `_2.xlsx`,
  `_3.xlsx` (30 itens idênticos e em branco cada, mesmos ids nos três,
  confirmados reprodutíveis). Mensagem curta pronta para enviar aos
  verificadores em
  `data/annotations/mensagem_para_verificadores.txt` (versionada — sem
  texto de comentário, só instrução).
- Bug encontrado e corrigido durante a implementação: concatenar uma
  planilha já rotulada (inteiros) com uma ainda em branco (lida do Excel
  como `NaN`) faz o pandas promover a coluna inteira para `float64`; uma
  comparação de string ingênua (`"0.0" != "0"`) descartava rótulos
  válidos como se estivessem em branco. Corrigido comparando
  numericamente (`pd.to_numeric(...).isin([0, 1, 2])`); teste de
  regressão adicionado.
- Reservado para o futuro (já registrado antes, reafirmado aqui): quando
  chegar a hora de anotar o conjunto de teste (686 itens, os que geram
  os números do TCC), repetir o esquema de segundo anotador em 10-20%
  da anotação, para haver um kappa reportável nos dados que sustentam a
  conclusão final — o lote de calibração atual (`batch2`) não precisa
  disso porque não vira resultado citado no texto.

## 2026-10-02 — Preservar anotações e iniciar OpenRouter/RAG

- Concluí os 606 itens do segundo lote e decidi não revisar novamente
  essa planilha. Preservar as duas planilhas originais e registrar seus hashes,
  sem completar evidências/notas ou substituir julgamentos humanos com IA.
  Validação completa: 627 rótulos `0`, 18 `1`, 61 `2` (706 itens).
  Snapshot agregado em `outputs/tables/sarcasm_calibration_snapshot.json`.
- Incertos permanecem incluídos no F1 geral de ofensividade e são reportados
  separadamente nos estratos. A anotação do teste e a abrangência da análise
  secundária ainda precisam ser tratadas antes da avaliação final.
- Adotar OpenRouter no lugar da API direta de Gemini.
  A chave existe, mas deve ser usada somente posteriormente. Nenhuma inferência
  real pelo OpenRouter nesta etapa; o catálogo público foi consultado sem chave.
- Priorizar embeddings locais para o início sem cobrança de API; alternativa
  OpenRouter também implementada. Modelo multilíngue inicial e revisão fixados
  no relatório do índice: 5.608 vetores de 384 dimensões, somente do treino.
  Há 34 textos acima do limite de 128 tokens do encoder; auditar a influência
  dessa truncagem na validação antes de congelar o experimento final.
- Implementar índice local de referência, mesmo prompt para baseline/RAG/ablação,
  parsing estrito, cache, retomada, registro das execuções e FastAPI local.
  Chamadas diretas permitem inspecionar o payload e o uso nesta etapa. Pinecone
  e LangChain continuam sem implementação; não registrar uma tentativa/falha
  ou equivalência de índices que não ocorreu.
- Reservar o teste; desenvolver/calibrar na validação. Próximo passo real:
  escolher um LLM fixo compatível com a conta gratuita e comparar cinco itens.
  Guia operacional: `docs/14_execucao_openrouter_rag.md`.

## 2026-12-18 — Critério de sucesso do RAG (D7)

- Decisão registrada antes de qualquer avaliação no teste: o RAG é
  considerado útil se aumentar o F1 da classe ofensiva em pelo menos 6 pontos
  percentuais sobre o mesmo LLM sem recuperação. Ganhos menores serão relatados
  como pequenos ou inconclusivos.

## 2026-12-18 — Revisão cega dos rótulos de sarcasmo da validação

- Suspeitei que os 18 casos sarcásticos da validação estivessem subestimados
  e reabri a revisão, alterando a decisão de 2026-10-02 de não revisar.
- Usei uma IA (Claude) para ler os 706 comentários, sem ver os rótulos, e listar 34 candidatos
  fortes e 48 possíveis. Dos 34 fortes, eu havia marcado 13 como sarcásticos,
  10 como incertos e 11 como não sarcásticos.
- A planilha de revisão junta os candidatos, os demais itens já marcados como
  sarcásticos e 30 controles sorteados, sem mostrar grupo, sugestão ou rótulo
  anterior. Meu novo julgamento vale nos dois sentidos. As planilhas
  originais não são alteradas; o teste não foi lido nem incluído.
- Limitação a relatar: a revisão é dirigida por sugestões de IA e foi motivada pela
  expectativa de encontrar mais casos; a nova taxa não é estimativa independente.

### Resultado da revisão cega (2026-12-18)

- 116 itens julgados por mim: 14 sarcásticos, 20 incertos, 82 não sarcásticos.
  Como todos os 18 positivos anteriores estavam na planilha, a contagem de
  sarcásticos claros da validação passaria de 18 para 14.
- Minha consistência com a primeira anotação nesses 116 itens: 58,6% de concordância exata,
  kappa 0,186 (três rótulos); kappa 0,494 para sarcástico versus demais. A amostra
  é enriquecida com casos difíceis, logo não representa a validação inteira.
- 23 itens foram marcados como sarcásticos em ao menos uma passada e 9 nas duas.
  Os 14 divergentes foram para `data/annotations/sarcasm_adjudication.xlsx`.
- Dos 34 candidatos fortes da IA, confirmei 11; nenhum dos 30 controles
  foi marcado como sarcástico.

### Rótulos finais de sarcasmo da validação (2026-12-18)

- Julguei os 14 divergentes. Em um deles marquei 0, mas minha justificativa descrevia
  sentido oposto ao literal; a conferência com a IA apontou isso e mudei para 1.
- Resultado: 11 sarcásticos, 56 incertos e 639 não sarcásticos (706 itens), em
  `outputs/tables/sarcasm_validation_final.json`. Planilhas originais preservadas.
- O desempate ocorreu no mesmo dia da revisão, sem intervalo de descanso.
- Com 11 casos, a análise do sarcasmo no HateBRXplain será qualitativa e a
  anotação do teste deixa de ser necessária.

## 2026-12-18 — Primeiro resultado real de LLM na validação (k = 5)

- Llama 3.1 8B Instruct local (pesos com hash registrado, 4 bits NF4, decodificação
  gulosa), 706 itens, três modos. Fonte: `outputs/tables/llm_validation_k5.json`.
- F1 ofensivo: sem RAG 0,760; RAG 0,800; RAG sem rationales 0,815; TF-IDF 0,765;
  voto dos 5 vizinhos 0,796.
- RAG − sem RAG: +4,0 pontos; IC 95% por publicação [−5,2; +9,4], por item
  [+0,8; +7,2]. Abaixo do critério de 6 pontos e inconclusivo por publicação.
- Sem a maior publicação a vantagem some (0,746 contra 0,754 sem RAG).
- O RAG eleva a revocação (0,652 → 0,782) e reduz a precisão (0,913 → 0,819).
- Os rationales não mostraram benefício: com eles o F1 foi 1,5 ponto menor.
- São resultados de validação, para desenvolvimento. O teste continua reservado.
- Regra de escolha de k, fixada antes de ver k = 3 e k = 10: maior F1 ofensivo do
  modo `rag` na validação. O modo com rationales segue como a abordagem principal,
  por ser a proposta do PCC; a versão sem rationales permanece como ablação.
- O relógio da execução teve um intervalo longo fora das chamadas, de causa não
  confirmada; as latências por chamada (mediana 2,8 s) não o incluem.

## 2026-12-18 — Segundo conjunto de dados para ironia

- Ampliei o estudo com outro conjunto: 11 casos sarcásticos são poucos e não há
  anotadores especialistas disponíveis.
- Escolhido o MultiPICo em português: aberto (CC BY 4.0), várias pessoas por item e
  postagem original incluída. O IDPT 2021 foi descartado como base principal: acesso
  por senha e tweets de treino coletados por hashtags.
- Divisão congelada antes de qualquer predição. Plano em
  `15_plano_experimentos_finais.md`.

## 2026-12-18 — Escolha de k e início da comparação de recuperadores

- F1 ofensivo de `rag` na validação: k = 3: 0,798; k = 5: 0,800; k = 10: 0,796.
  Pela regra fixada, k = 5. As diferenças são mínimas: k quase não influencia aqui.
- Em todos os k, retirar os rationales deu F1 igual ou maior (0,805; 0,815; 0,800).
- Implementados E5, BM25 e fusão híbrida, conforme o plano do documento 15. Índice E5:
  5.608 itens de treino, 768 dimensões, nenhum texto truncado.

## 2026-12-18 — Recuperador escolhido e configuração congelada para o teste

Validação, modo `rag`, k = 5, mesmo LLM e prompt. Sem RAG: 0,760.

| Recuperação | F1 ofensivo | RAG − sem RAG | IC 95% por publicação | Sem a maior publicação |
|---|---|---|---|---|
| MiniLM densa | 0,800 | +4,0 | [−5,2; +9,4] | −0,8 |
| E5 densa | 0,8168 | +5,6 | [−2,4; +12,2] | +1,4 |
| E5 + BM25 | 0,8167 | +5,6 | [+0,3; +11,6] | +3,3 |
| BM25 | 0,813 | +5,3 | [+1,9; +8,9] | +3,9 |

- E5 densa e híbrida empatam (menos de 0,1 ponto). Pela regra, fica a mais simples:
  **E5 densa, k = 5**. A vantagem da E5 densa depende mais da maior publicação do que
  a das outras duas; a regra não foi alterada depois de ver esse resultado.
- Nenhuma variante atinge os 6 pontos na validação. O valor da escolhida é otimista,
  pois foi a melhor entre seis configurações.
- O McNemar para acurácia não indica diferença (p = 0,25): o ganho de F1 vem de mais
  revocação (0,652 → 0,827) com menos precisão (0,913 → 0,807).
- Congelados para o teste: LLM, prompt, decodificação, índice E5
  (`5c01d184…`), k = 5 e os modos `baseline`, `rag` e `rag_no_rationales`.
- A ablação sem rationales com E5 não foi executada na validação; será medida no teste.
- Fontes: `outputs/tables/llm_validation_k5_e5_{dense,hybrid,bm25}.json`.

## 2026-12-18 — Regras do Experimento 2, fixadas antes de qualquer predição

- Prompt `prompts/irony_system_v1.txt`, saída com rótulo e justificativa. Recuperação
  E5 densa sobre a base do MultiPICo, resposta antes da postagem no texto de busca.
- Um teste de formato com 5 itens da validação só verifica se o fluxo funciona.
- k em {3, 5, 10}: maior F1 irônico de `rag_post` na validação; empate até 0,1 ponto,
  o menor k. O mesmo k vale para `rag_nopost`.
- O prompt só muda se houver erro evidente de tarefa ou formato (por exemplo, todas as
  respostas com o mesmo rótulo). Toda versão usada será relatada.
- Cada texto dos exemplos é cortado em 300 caracteres (13% das postagens e 7% das
  respostas da base), porque prompts acima de cerca de 3.400 tokens não cabem na GPU.
  O item avaliado nunca é cortado. Decisão tomada só pelo comprimento dos textos,
  inclusive os do teste, sem rótulos nem métricas. O primeiro teste de formato parou
  por falta de memória e não foi usado.

## 2026-12-18 — Escolha de k para ironia

Validação do MultiPICo, 200 respostas (66 irônicas), com a postagem original:

| Sistema | F1 irônico | Precisão | Revocação | Macro-F1 |
|---|---|---|---|---|
| Marcar tudo como irônico | 0,496 | 0,330 | 1,000 | 0,248 |
| LLM sem RAG | 0,519 | 0,373 | 0,848 | 0,477 |
| RAG, k = 3 | 0,452 | 0,360 | 0,606 | 0,508 |
| RAG, k = 5 | 0,480 | 0,390 | 0,621 | 0,545 |
| RAG, k = 10 | 0,451 | 0,378 | 0,561 | 0,535 |

- Pela regra fixada, k = 5. Nenhum k superou o LLM sem RAG: com k = 5 a diferença é de
  −3,9 pontos, IC 95% por postagem [−11,7; +3,6].
- O LLM tende a marcar ironia em excesso. O RAG reduz esse excesso, o que aumenta o
  macro-F1, mas perde casos irônicos, e o F1 da classe irônica cai.
- A postagem original não ajudou o LLM sem RAG (0,519 com ela; 0,521 sem ela).
- Sem a postagem, o RAG com k = 5 também não ajudou: 0,492 contra 0,521.
- O prompt foi mantido: não houve rótulo único nem erro de formato.
- Fonte: `outputs/tables/irony_validation_k.json`.

## 2026-12-18 — Foco da análise final

- Decisão: concentrar o TCC na ofensividade e em quatro perguntas práticas, descritas
  em `15_plano_experimentos_finais.md`. Ironia entra como estudo complementar curto.
- Motivo: sarcasmo e ironia são só dois entre muitos estilos de linguagem, e o escopo
  do PCC já exclui uma avaliação geral de sarcasmo. Uma análise curta e aplicável vale
  mais do que cobrir muitos fenômenos.
- Nada muda nos testes: todas as condições planejadas são executadas e relatadas.
- Registrado antes de qualquer resultado no teste.

## 2026-12-18 — Estudo de ironia encerrado na validação

- Decisão: cancelar o teste do Experimento 2 antes de qualquer predição. Os resultados
  da validação continuam relatados.
- Motivo: o MultiPICo tem ironia em conversas gerais, não em ofensas. O tema do PCC é a
  ofensa, inclusive quando aparece escondida em sarcasmo. A escolha é de foco: na
  validação o RAG não ajudou na ironia, e isso será dito no texto.
- O teste de ofensividade segue como planejado. Nenhum resultado do teste foi visto.

## 2026-12-18 — Ofensa aberta ou escondida

- Decisão: separar as ofensas em só dois grupos, por leitura humana. **Aberta** é a que
  qualquer pessoa percebe na hora: xingamento, ameaça ou acusação direta. **Escondida** é
  a que só se percebe pelo tom ou por uma referência: sarcasmo, apelido, indireta, meme.
  Com as duas no mesmo comentário, vale aberta.
- Motivo: na ofensa escondida falta contexto, e contexto é o que o RAG acrescenta. Uma
  lista de tipos foi descartada, porque eles se misturam e os grupos ficariam pequenos.
- A planilha traz só comentários que a base já rotula como ofensivos, com o dono da
  publicação. Não mostra votos nem respostas da IA.
- Ensaio: 50 sorteados das 353 ofensas da validação, para ajustar o guia.
- O nome do dono da publicação vem do `HateBR.csv` oficial, na mesma revisão do
  HateBRXplain. Os 7.000 textos e rótulos coincidem por `id`.
- Amostra: `outputs/tables/leitura_ofensas_ensaio_audit.json`.

## 2026-12-18 — Exemplos sorteados e palavra nova

Verificações exploratórias na validação, com o mesmo LLM e o mesmo prompt.

**Exemplos sorteados.** Os 5 exemplos parecidos foram trocados por 5 sorteados do treino.

| Condição | F1 ofensivo | Precisão | Revocação |
|---|---|---|---|
| LLM sem exemplos | 0,760 | 0,913 | 0,652 |
| 5 exemplos sorteados | 0,818 | 0,809 | 0,827 |
| 5 exemplos parecidos (RAG) | 0,817 | 0,807 | 0,827 |

- O ganho vem de ver exemplos já julgados. A busca não mostrou vantagem: diferença de F1
  com IC 95% por publicação de [−2,5; +6,8] pontos.
- Nas ofensas escondidas a busca achou 70% e o sorteio 64%, diferença com IC 95% de
  [−2,9; +14,3] pontos. A separação entre aberta e escondida ainda é provisória.
- Decisão: rodar a mesma condição no teste, definida antes de abrir qualquer resultado.
  Sem ela, o ganho do RAG seria atribuído à busca sem prova.

```bash
python -m scripts.run_random_examples data/raw/HateBRXplain.csv \
  --local-model-dir "$LLM_HOME/models/Meta-Llama-3.1-8B-Instruct" \
  --split test --confirm-final-test-run \
  --run-dir outputs/experiments/llama31_test_random_v1
```

**Palavra nova.** Em 82 comentários ofensivos, um xingamento deu lugar a uma palavra
inventada, em 91 trocas.

| O que o LLM recebeu | Ofensas achadas |
|---|---|
| Nada | 76% |
| 5 comentários parecidos | 96% |
| Só a explicação certa, de que é insulto | 100% |
| Só a explicação trocada, de que é elogio | 71% |

- O LLM segue a explicação que recebe, certa ou errada.
- A busca quase não acha a palavra nova: com 5 exemplos dela no material, trouxe algum em
  20% dos casos. A explicação precisa entrar quando a palavra aparece no comentário.
- Limite: em 10 frases que só citam a palavra, 4 foram marcadas por engano. Com "idiota",
  que o LLM já conhece, foram 3.

## 2026-12-19 — Sai a divisão aberta ou escondida, entra exemplos ou explicação

- Li as 50 ofensas do ensaio: 25 sem ofensa visível, 23 abertas e só 2 escondidas.
- A separação provisória, feita por uma IA, não se sustentou: das 9 que ela chamou de
  escondidas nesse ensaio, só 1 coincidiu com a minha leitura. Os números por ofensa aberta e
  escondida registrados acima não entram no trabalho.
- Decisão: abandonar essa divisão. Com tão poucas escondidas, o teste não teria casos
  suficientes, e não há motivo para ler as 343 ofensas dele.
- Achado: a dificuldade está na fronteira entre crítica e ofensa. Foi uma leitura só, e eu já
  sabia que a base marcava todas como ofensivas. Vale como indício.
- No lugar entra o que já existe na base: ofensas em que os 3 anotadores do HateBR concordam
  e ofensas em que só 2 marcaram.
- A pergunta do trabalho passa a ser que contexto ajuda mais, exemplos já julgados ou a
  explicação da palavra. O desenho está em `15_plano_experimentos_finais.md`.
- Nenhum resultado do teste foi aberto.

## 2026-12-19 — Uma pessoa decide a dúvida

Na validação, o RAG e o TF-IDF erram em comentários diferentes. Comparei formas de juntar os dois:

| Regra | Ofensas achadas | Enganos | Uma pessoa lê |
|---|---|---|---|
| RAG | 82,7% | 19,8% | nada |
| Voto da maioria: LLM sozinho, RAG e TF-IDF | 78,2% | 9,6% | nada |
| Pessoa decide quando LLM sozinho e RAG discordam | 85,0% | 5,9% | 18,1% |
| Pessoa decide quando RAG e TF-IDF discordam | 95,5% | 5,4% | 32,0% |
| Pessoa decide quando algum dos três discorda | 96,6% | 2,0% | 41,4% |

- Decisão: usar RAG contra TF-IDF. Acha quase o mesmo que a última regra, com menos leitura.
- A conta supõe que a pessoa sempre acerta. Ler 32% ao acaso acharia 88% das ofensas, com
  13,5% de enganos.
- A regra foi escolhida na validação, então só o teste diz se ela se mantém.

## 2026-12-19 — Acusação não é o mesmo que xingamento

- "Bandido", "ladrão" e "corrupto" podem ser ataque ou se referir a um fato. A base não diz se
  a acusação é verdadeira, e o trabalho não julga isso. O rótulo diz se o comentário ofende.
- No treino e na validação, as pessoas concordam menos nessas palavras. Só 2 dos 3 anotadores
  marcaram ofensa em 16% dos comentários ofensivos com "bandido", 19% com "ladrão" e 24% com
  "corrupto", contra 10% com idiota, imbecil, lixo, canalha, nojento e vagabundo.
- Decisão: no Experimento 3, relatar as três em separado das outras dez. Definido antes de rodar.
- Limite para o texto: o sistema reconhece ataque, não confere fatos.

```bash
python -m scripts.run_new_words data/raw/HateBRXplain.csv \
  --local-model-dir "$LLM_HOME/models/Meta-Llama-3.1-8B-Instruct" \
  --split test --confirm-final-test-run \
  --run-dir outputs/experiments/llama31_test_new_words_v1
```

## 2026-12-19 — Resultado do teste final

Todos os resultados foram abertos de uma vez, com a conta registrada antes, e o método não muda
mais. Depois de abrir, acrescentei à conta só o TF-IDF lendo os comentários com palavra nova,
que estava no plano e tinha ficado de fora. Fonte: `outputs/tables/test_final.json`.

**Exemplos**, 686 comentários, 343 ofensivos, 12 publicações:

| Sistema | Ofensas achadas | Enganos | F1 ofensivo |
|---|---|---|---|
| LLM sem exemplos | 79,0% (271) | 2,6% (9) | 0,870 |
| 5 exemplos sorteados | 89,8% (308) | 14,9% (51) | 0,877 |
| 5 exemplos parecidos (RAG) | 89,2% (306) | 15,2% (52) | 0,873 |
| RAG sem *rationales* | 89,2% (306) | 15,5% (53) | 0,872 |
| TF-IDF | 80,5% (276) | 19,5% (67) | 0,805 |
| Voto da maioria | 88,3% (303) | 5,8% (20) | 0,910 |
| Pessoa decide a dúvida, lendo 24,3% | 95,9% (329) | 4,1% (14) | 0,959 |

- **O critério de 6 pontos não foi atingido.** O RAG ganhou 0,3 ponto de F1, com IC 95% por
  comentário de [−2,5; +3,1]. Ele acha mais ofensas e, em troca, engana-se mais.
- A busca não superou o sorteio (−0,5 ponto, [−2,8; +2,0]) e os *rationales* não mudaram o
  resultado (+0,1 ponto, [−1,7; +1,9]).
- Onde só 2 dos 3 anotadores marcaram ofensa, 32 comentários: 47% sem exemplos e 75% com RAG.
  Onde os 3 marcaram, 311 comentários: 82% e 91%.
- A regra da pessoa se manteve. Ler a mesma quantidade ao acaso acharia 91,8%, com 11,5% de
  enganos.

**Palavra nova**, 127 trocas em 109 comentários:

| O que a IA recebeu | Total | Acusação de crime (47) | Outros xingamentos (80) |
|---|---|---|---|
| Nada | 86,6% | 78,7% | 91,2% |
| 5 exemplos parecidos | 90,6% | 85,1% | 93,8% |
| Só a explicação | 100% | 100% | 100% |
| Explicação e 4 exemplos | 97,6% | 93,6% | 100% |
| TF-IDF treinado sem a palavra | 68,5% | 72,3% | 66,2% |

- A explicação funcionou (+13,4 pontos, [7,8; 19,7]) e ganhou dos exemplos (+9,4 pontos,
  [4,4; 15,4]), pelos critérios do plano. Vale também só para as 7 palavras fora do piloto.
- O glossário achou a ficha certa em 127 de 127 trocas pela palavra e em 119 pelo significado.
- **Custo:** nos 130 usos inofensivos, a IA marcou 25 sem explicação, 79 com explicação e 18
  quando a frase trazia o xingamento original. Ela aprende que a palavra é insulto, mas nem
  sempre percebe quando alguém só a cita.

## 2026-12-19 — Leitura de 50 erros do RAG

Li 25 das 37 ofensas perdidas e 25 dos 52 enganos do teste, sorteados com semente 42, e marquei
um motivo principal em cada um.

| Motivo | Ofensas perdidas | Enganos |
|---|---|---|
| Crítica dura ou acusação, sem xingamento | 15 | 6 |
| Deboche, ironia, indireta ou brincadeira | 6 | 4 |
| Falta contexto: publicação, fato ou gíria | 2 | 1 |
| A base parece errada | 2 | 0 |
| Ofensa clara que o LLM não viu | 0 | não se aplica |
| Nada de ofensivo, e o LLM marcou | não se aplica | 14 |

- "Corrupta" e "hipócrita" contam como acusação, e não como xingamento. Por isso entram na
  primeira linha, mesmo quando o ataque é direto.
- Em 22 dos 25 enganos, o LLM sem exemplos tinha acertado. O erro apareceu com os exemplos.
- Em 32 dos 50 erros, o TF-IDF discordou do RAG, e o comentário iria para uma pessoa.
- Corrigi na planilha 14 marcações digitadas como 6, que não existe na guia, para 5.
- Limite: uma leitura só, e eu já sabia que o sistema tinha errado. Mostra tipos de erro, não
  porcentagens.

## 2026-12-19 — Por que os exemplos ajudam pouco: contas depois do teste

Contas descritivas sobre as respostas já gravadas. Não escolhem método nem provam causa. Fonte:
`outputs/tables/test_extra.json`, comando em `6_guia_codigo.md`.

**O que muda quando entram os exemplos:** 41 ofensas a mais e 6 a menos; 43 enganos novos e nenhum
dos 9 antigos corrigido. Em 5 dos 52 enganos, o LLM citou uma palavra que estava só no exemplo.

**Gravidade e discurso de ódio**, pela versão do HateBR que traz esses rótulos, casada pelo texto
(295 das 343 ofensas do teste e 297 das 353 da validação). Ofensas achadas, sem e com exemplos:

| Grupo | Teste | Validação |
|---|---|---|
| Leve | 64% → 82% (67) | 59% → 79% (131) |
| Média | 80% → 89% (140) | 71% → 86% (125) |
| Pesada | 98% → 99% (87) | 70% → 83% (40) |
| Discurso de ódio | 91% → 93% (116) | 63% → 86% (70) |

- O ganho é maior na ofensa leve, nas duas partes. No discurso de ódio elas discordam, e não
  afirmo nada.
- Essa versão do arquivo tem 702 comentários com discurso de ódio, e o artigo informa 727. Uso 727
  ao descrever a base e os 186 casados só nesta conta.

**Onde ofensa é rara:** se 10% dos comentários forem ofensas, de cada 100 marcados o LLM sozinho
acerta 77, e com exemplos 40.

**Tamanho do teste:** a margem do ganho em ofensas achadas é de 6 a 14 pontos. Com 20 mil
comentários do mesmo tipo, seria de 10 a 11. Mais dados diminuem a margem, não aumentam o ganho.

**Ironia:** o resultado da validação do MultiPICo volta como um achado, sem rodar nada novo. Com
a postagem, os exemplos baixaram as ironias achadas de 85% para 62% e os enganos de 70% para 48%.
É o efeito contrário ao das ofensas, sem ganho no total.

**Leitura dos resultados:** exemplos mudam o quanto o LLM desconfia, para mais ou para menos. Os
dois contextos testados são RAG; o que muda é o material entregue.

## 2026-12-19 — Resultado da explicação com os dois lados

Plano e regra registrados antes de rodar, em `15_plano_experimentos_finais.md`. Fonte:
`outputs/tables/test_two_sides.json`.

| O que a IA recebeu | Ofensas achadas (127) | Frases inofensivas marcadas (130) |
|---|---|---|
| Nada | 86,6% | 34 |
| Explicação antiga | 100% | 77 |
| Explicação com os dois lados | 99,2% | 60 |
| Xingamento original, sem explicação | não se aplica | 23 |

- **Não funcionou pela regra.** Os enganos caíram 13 pontos, com IC 95% por frase de [−25; −4], e
  precisavam cair pela metade. As ofensas se mantiveram: só 1 das 127 se perdeu.
- 39 dos 60 enganos vêm de 3 frases em que alguém conta que foi xingado, ou lamenta isso. A IA
  confunde quem ataca com quem foi atacado. Vi isso depois, então é hipótese.
- Entra como limite. Não há segunda tentativa com outro texto.

```bash
python -m scripts.run_two_sides data/raw/HateBRXplain.csv \
  --local-model-dir "$LLM_HOME/models/Meta-Llama-3.1-8B-Instruct" \
  --run-dir outputs/experiments/llama31_test_two_sides_v1
python -m scripts.analyze_two_sides --run-dir outputs/experiments/llama31_test_two_sides_v1 \
  --previous-run-dir outputs/experiments/llama31_test_new_words_v1 \
  --output outputs/tables/test_two_sides.json
```

## 2026-12-19 — Apresentação reorganizada

- Entram: ofensa e discurso de ódio, como a busca funciona, por que os exemplos erram, gravidade,
  ironia, perguntas e respostas.
- Cada limite passa a dizer o que muda no resultado. Sai a comparação de "comunista" entre perfis.
- Casos reais aparecem reescritos, porque o repositório é público e não versiona comentários.
