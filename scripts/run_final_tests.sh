#!/usr/bin/env bash
# Testes finais, uma única avaliação por experimento. Pode ser reexecutado: continua
# de onde parou. Espera a fonte de energia antes de cada experimento.
set -euo pipefail
cd "$(dirname "$0")/.."

LLM_HOME="${LLM_HOME:-$HOME/.local/share/rag-hatespeech-llm}"
PYTHON="$LLM_HOME/venv/bin/python"
LOCAL_LLM=(--local-model-dir "$LLM_HOME/models/Meta-Llama-3.1-8B-Instruct"
  --model meta-llama/Llama-3.1-8B-Instruct)
export PYTHONPATH=src OMP_NUM_THREADS=4

wait_for_power() {
  until grep -qs 1 /sys/class/power_supply/A*/online; do sleep 20; done
}

wait_for_power
"$PYTHON" -m scripts.run_llm_experiment data/raw/HateBRXplain.csv --live \
  "${LOCAL_LLM[@]}" --tolerate-format-issues --embedding-backend local \
  --embedding-model intfloat/multilingual-e5-base \
  --index data/interim/train_index_e5_base.npz --retriever dense --top-k 5 \
  --modes baseline rag rag_no_rationales --limit 0 --max-api-requests 3000 \
  --split test --confirm-final-test-run \
  --run-dir outputs/experiments/llama31_test_final_v1

wait_for_power
"$PYTHON" scripts/run_irony_experiment.py data/raw/multipico/multipico_anonimized.csv \
  "${LOCAL_LLM[@]}" --top-k 5 \
  --conditions baseline_post rag_post baseline_nopost rag_nopost \
  --split test --confirm-final-test-run \
  --run-dir outputs/experiments/irony_test_final_v1
