# 배포판을 로컬에서 미리 확인할 때 사용하는 스크립트입니다.
# Ollama/torch 없이 동작하는지 그대로 재현합니다.

$env:RAG_BACKEND = "keyword"
$env:RAG_DATA_MODE = "real"
$env:RAG_REQUIRE_REAL_EVIDENCE = "1"
$env:LLM_PROVIDER = "precomputed"
$env:PRECOMPUTED_LLM_PATH = "precomputed/llm_outputs.json"

python -m streamlit run app.py
