# Policy Bridge — 체험용 배포판

`policy_bridge_v2`(원본, 로컬 Ollama + BGE-M3 개발용) 폴더는 그대로 두고,
**"여러 사람이 배포된 링크로 체험만 해볼 수 있게"** 하려는 목적에 맞춰
완전히 분리된 폴더입니다. 이 폴더는:

- Ollama가 필요 없습니다 (LLM 호출 없이, 미리 만들어 둔 문구를 재사용)
- torch / sentence-transformers가 필요 없습니다 (BGE-M3 대신 순수 Python 키워드 검색)
- 자유 입력(나이·소득·지역·거주상태)은 원본과 동일하게 그대로 유지됩니다

즉 `requirements.txt`에는 `streamlit`, `numpy`, `pandas`, `openpyxl`만 있고,
어떤 무료/저사양 호스팅에도 무겁지 않게 올라갑니다.

## 왜 이렇게 나뉘어 있는가

| 필드 | 무엇에 의존하나 | 처리 방식 |
|---|---|---|
| `easy_summary` / `additional_checks` / `caution` / `used_chunk_ids` | 정책 + 검색된 근거 + 가능성 분류 (조합이 유한함) | **사전 계산** — 실제 Ollama가 만든 문구를 `precomputed/llm_outputs.json`에서 그대로 재사용 |
| `recommendation_reason` | 사용자가 자유 입력하는 나이·지역·거주상태 (조합이 무한함) | **런타임 즉석 조합** — LLM 없이 근거 텍스트 + 입력값을 문장으로 이어붙임 (`easy_explainer.py`의 `_reason_from_context`) |

RAG 검색은 `RAG_BACKEND=keyword`로 고정합니다(TF-IDF 기반, `rag_retriever.py`의
`KeywordBackend`). 이래야 정책 추천 자체는 사용자 입력에 따라 실시간으로 계속
동작하면서도, 검색에 BGE-M3/torch가 전혀 필요 없습니다.

## 배포 전 — 로컬에서 딱 한 번 해야 하는 일

사전 계산 데이터가 없으면 앱이 죽지는 않지만(안전하게 RAG 근거 기반 fallback
문구로 대체됨), "쉬운 설명"이 LLM 특유의 자연스러운 문장이 아니라 근거 원문을
그대로 붙인 문구로 나옵니다. 실제 LLM 품질을 보여주려면 아래를 한 번 실행하세요.

```powershell
# 로컬 PC에 Ollama가 설치·실행 중이어야 합니다 (배포 서버에는 필요 없음)
ollama pull gemma3:4b

cd policy_bridge_v2_deploy
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\precompute_llm_outputs.py
```

실행이 끝나면 `precomputed/llm_outputs.json`에 실제 Ollama 결과가 채워집니다.
스크립트는 정책 6종 × 대표 지역 8곳 × 프로필 아키타입 5개를 조합해서 실제로
나올 수 있는 `(정책, 지역, 가능성)` 조합을 최대한 많이 채웁니다. 끝에 출력되는
"저장됨 / 실패 / 근거 없음" 요약으로 커버리지를 확인할 수 있습니다.

이 파일(`precomputed/llm_outputs.json`)까지 만든 뒤에 배포하세요.

## 로컬에서 미리 확인하기

```powershell
.venv\Scripts\pip install -r requirements.txt
.\run_local.ps1
```

`run_local.ps1`은 배포 환경과 동일한 환경변수(`RAG_BACKEND=keyword`,
`LLM_PROVIDER=precomputed`)로 앱을 켭니다. 이 상태에서 정상 동작하면
배포 서버에서도 동일하게 동작합니다.

## 배포하기

호스팅 플랫폼(Streamlit Community Cloud, Render 등)에서:

1. 이 폴더(`policy_bridge_v2_deploy`)를 저장소 루트로 배포합니다.
2. 플랫폼의 "환경변수" 설정에 `.env.example`의 값들을 그대로 등록합니다
   (`RAG_BACKEND=keyword`, `LLM_PROVIDER=precomputed` 등). `app.py`는
   `.env` 파일을 자동으로 읽지 않으므로 반드시 플랫폼 설정 화면에 등록해야
   합니다.
3. `requirements.txt` 설치 시 torch가 없으므로 빌드 시간과 메모리 사용량이
   원본 대비 훨씬 적습니다.

## 정책 데이터나 공고 데이터를 바꾸면?

`data/` 또는 `recommendation_engine.py`의 `POLICY_DB`가 바뀌면
`precomputed/llm_outputs.json`의 캐시 키가 어긋날 수 있습니다.
`scripts/precompute_llm_outputs.py`를 다시 실행해서 파일을 갱신하세요.
갱신 전에도 앱이 깨지지는 않고, 새로 생긴 조합만 안전한 fallback 문구로
보여집니다.

## 이 폴더에 없는 것 (의도적으로 제외)

- `check_ollama.py`, `verify_project.py`, `test_*.py`, `setup_windows.ps1`,
  `run_app.ps1`, `run_safe_mode.ps1`, `app_backup*.py` — 개발용 도구/백업이라
  체험용 배포에는 불필요합니다.
- `index_final.html` — UI 디자인 시안 참고 파일일 뿐, `app.py`가 런타임에
  읽지 않습니다.
- `공고_모음_링크_반영.csv` — `app.py`가 참조하지 않는 파일입니다
  (실제로 쓰이는 건 `공고_모음_수정.xlsx`).
