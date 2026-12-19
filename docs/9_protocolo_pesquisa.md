# Protocolo de pesquisa

Desenho derivado da versão final do PCC, de 22 de julho de 2026. Os detalhes da
execução estão em [`15_plano_experimentos_finais.md`](15_plano_experimentos_finais.md)
e o histórico das decisões em [`12_decisoes.md`](12_decisoes.md).

## Pergunta principal

O uso de exemplos contextuais e *rationales* recuperados do conjunto de treino
melhora a classificação de ofensividade, especialmente em comentários sarcásticos,
quando comparado ao mesmo LLM sem recuperação?

## Variáveis e rótulos

- Alvo principal: `offensive_label`, fornecido pelo HateBRXplain.
- Variável de análise: `human_sarcasm_label`, criada por anotação humana.
- Evidência recuperada: exemplos de treino e seus *rationales* de ofensividade.
- O rótulo de sarcasmo não será inferido a partir dos *rationales*.

## Desenho experimental

1. Auditar o dataset original sem transformar os textos.
2. Preservar uma cópia bruta imutável; toda correção deve ocorrer em dados derivados
   e constar em relatório.
3. Validar os IDs fornecidos pela fonte e verificar duplicatas exatas e textos
   normalizados antes de separar os dados.
4. Separar treino, validação e teste com `StratifiedGroupKFold`, agrupando pela
   versão canônica de `link_post` e estratificando por ofensividade.
5. Persistir os IDs e verificar automaticamente a ausência de sobreposição entre
   partições.
6. Usar somente o treino como base de recuperação.
7. Selecionar um piloto balanceado de 100 itens da validação (50 por classe de
   ofensividade) para refinar e congelar o guia de sarcasmo antes de tocar o teste.
8. Anotar sarcasmo na validação, com decisão final humana, para análise qualitativa.
9. Comparar o mesmo LLM com baseline sem recuperação, RAG e uma ablação
   sem *rationales*.
10. Avaliar uma única vez no teste completo e discutir os casos sarcásticos da validação.

## Métricas previstas

- Principal: F1 da classe ofensiva.
- Complementares: precisão, revocação, macro-F1 e matriz de confusão.
- Anotação: distribuição, incerteza e Cohen's kappa em amostra anotada
  independentemente por duas pessoas, se houver segundo anotador.
- Intervalos de confiança e comparações pareadas considerarão `link_post` como
  unidade de reamostragem, evitando tratar comentários da mesma publicação como
  observações totalmente independentes.

## Controles contra vazamento

- Fixar semente e persistir IDs das partições.
- Manter cada `link_post` canônico em uma única partição.
- Nunca recuperar exemplos da validação ou do teste.
- Não ajustar prompt ou hiperparâmetros pelo resultado final do teste.
- Registrar modelo, prompt, parâmetros, custo e data de cada execução.

## Definições adotadas

- LLM: Llama 3.1 8B Instruct, local, em 4 bits, com decodificação gulosa.
- Recuperação: `multilingual-e5-base`, similaridade de cosseno, k = 5.
- Índice local no lugar de Pinecone, e chamadas diretas no lugar de LangChain: com
  5.608 itens a busca exata é imediata e cada prompt pode ser inspecionado.
- Itens de sarcasmo `incerto` entram no F1 geral e são relatados à parte.
- Critério de sucesso: ao menos 6 pontos de F1 sobre o mesmo LLM sem recuperação.
- Um estudo de ironia com o MultiPICo em português foi encerrado na validação, por tratar
  de conversas gerais e não de ofensas.
