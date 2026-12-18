# Arquitetura do pipeline experimental

Este documento descreve, componente a componente, o pipeline necessário
para executar o experimento descrito no PCC/protocolo de pesquisa. Cada
componente tem um estado (feito, planejado, bloqueado) e uma justificativa
de design. O critério geral: preferir a solução mais simples que resolva o
problema real, e só adicionar uma dependência nova quando uma justificativa
específica exigir.

## Visão geral do fluxo

```
data/raw/HateBRXplain.csv
        │
        ▼
  inspect_dataset.py  ──────────────► outputs/tables/dataset_audit.json
        │
        ▼
  create_splits.py  ────────────────► data/processed/split_manifest.csv
        │                              outputs/tables/split_audit.json
        ▼
  ┌─────────────────────────────────────────────────────────┐
  │ split_manifest.csv define: train / validation / test     │
  └─────────────────────────────────────────────────────────┘
        │
        ├──► run_baseline.py (TF-IDF + LogReg, treino → validação)
        │
        ├──► [piloto de sarcasmo: 100 itens da validação, anotação humana]
        │
        ├──► [índice RAG: apenas split == "train"]
        │
        ├──► [baseline Gemini sem recuperação]
        │
        ├──► [RAG: recuperação + prompt + geração via Gemini]
        │
        └──► [avaliação final única no teste + estrato sarcástico]
```

## Componentes

### 1. Ingestão — feito

`data/raw/HateBRXplain.csv`, obtido manualmente (instruções no
README), hash fixado em 12_decisoes.md. Não há script de download
automatizado por decisão deliberada: o dataset tem licença CC BY-NC 4.0 e
não deve ser redistribuído nem baixado silenciosamente sem que o usuário
veja de onde vem.

### 2. Auditoria do dataset — feito

`scripts/inspect_dataset.py` (autocontido). Produz
`outputs/tables/dataset_audit.json`, um relatório agregado (sem texto de
comentários) com verificações binárias (`checks`). Decisão de design: o
relatório é sempre determinístico e seguro para versionar, porque nunca
inclui texto bruto — apenas contagens.

### 3. Normalização mínima — feito, por decisão deliberada de escopo mínimo

`normalize_for_comparison()` (duplicada intencionalmente em
`scripts/inspect_dataset.py` e `src/rag_hatespeech_ptbr/splits.py`, ver
8_auditoria_vazamento.md para a razão) normaliza Unicode (NFKC), *casefold*
e colapsa espaços — apenas para comparação, nunca sobrescreve o texto
original. Isso é suficiente para detectar duplicatas quase-idênticas sem
correr o risco de alterar sinais linguísticos (caixa, pontuação, emojis)
que a Etapa 1 do plano de dados explicitamente proíbe remover.

### 4. IDs estáveis — feito

O próprio `id` do HateBRXplain já é estável, único e não textual — não foi
necessário gerar um novo. Verificado em `dataset_audit.json`
(`ids_are_complete_and_unique: true`).

### 5. Deduplicação — feito (detecção); decisão de tratamento não foi necessária

Zero duplicatas exatas ou normalizadas foram encontradas
(`exact_duplicate_comments: 0`, `normalized_duplicate_comments: 0`). Não
houve necessidade de decidir entre manter/consolidar/excluir grupos, porque
não há grupos.

### 6. Split reprodutível — feito

`src/rag_hatespeech_ptbr/splits.py` implementa `StratifiedGroupKFold`
(scikit-learn, já uma dependência) agrupado por `link_post` canônico.
Escolha: usar a implementação de referência do scikit-learn em vez de
lógica de split manual, porque já resolve estratificação + agrupamento de
forma testada e citável.

### 7. Baseline determinístico — feito

`src/rag_hatespeech_ptbr/baseline.py`: `TfidfVectorizer` +
`LogisticRegression`, ambos do scikit-learn (já dependência do projeto —
nenhuma dependência nova). Ajustado apenas no treino, avaliado na
validação por padrão. Ver 6_guia_codigo.md.

Justificativa de escolha: um baseline TF-IDF + regressão logística é
determinístico, rápido, não depende de rede/API, e é o tipo de baseline que
a literatura de discurso de ódio usa como piso de comparação (citado no
próprio PCC, seção 1.1, como "abordagens estatísticas anteriores"). Serve
para responder ao objetivo específico "analisar as limitações de
classificadores textuais" com um número real, não apenas uma afirmação
teórica.

### 8. Recuperação e índice

- `retrieval.py`: embeddings locais (`multilingual-e5-base`) e índice por cosseno,
  validado para conter exatamente os IDs do treino.
- `ranking.py`: BM25 e fusão híbrida, comparados na validação.
- O índice é um arquivo local com hash registrado. Pinecone não foi usado: com 5.608
  vetores a busca exata é imediata e não depende de serviço externo.

### 9. Prompts

Arquivos de texto versionados em `prompts/`, com hash registrado em cada execução.
LangChain não foi usado: chamadas diretas deixam cada prompt visível para inspeção.

### 10. Execução do LLM

`llm.py` monta o prompt e lê a saída estruturada. `local_llm.py` executa o Llama 3.1 8B
Instruct em 4 bits; `openrouter.py` oferece a mesma interface por API. As três condições
(`baseline`, `rag`, `rag_no_rationales`) usam o mesmo modelo e o mesmo prompt de sistema.

### 11. Experimentos

`experiments.py` (ofensividade) e `irony.py` (ironia) gravam cada predição assim que fica
pronta, continuam execuções interrompidas e recusam configuração diferente no mesmo
diretório. Todo acesso ao teste fica registrado.

### 12. Avaliação e comparação

`metrics.py` calcula F1, precisão, revocação, macro-F1 e matriz de confusão.
`analysis.py` compara sistemas no mesmo conjunto, com intervalo de confiança por
publicação, por item, sem a maior publicação e por estrato de sarcasmo.

### 13. Saídas

Agregados em `outputs/tables/`, versionados; predições individuais em
`outputs/experiments/`, somente locais.

### 14. Demonstração

`api.py` oferece um serviço FastAPI local para classificar um comentário.
