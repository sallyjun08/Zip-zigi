# -*- coding: utf-8 -*-
"""
LLM 출력 사전 계산 스크립트 (개발자 로컬 전용)
===========================================

체험용 배포 버전은 Ollama도 BGE-M3(torch)도 없이 동작하도록 만들어졌습니다.
대신 이 스크립트를 "배포 전, 로컬에서 딱 한 번" 실행해 실제 Ollama가 만든
문구를 precomputed/llm_outputs.json에 저장해 둡니다. 배포된 앱은 이 파일만
읽고 LLM을 호출하지 않습니다.

실행 전 준비물 (로컬 PC 기준, 배포 서버에는 필요 없음):
    ollama pull gemma3:4b
    ollama serve   (또는 이미 실행 중인 Ollama)

실행:
    cd policy_bridge_v2_deploy
    python scripts/precompute_llm_outputs.py

무엇을 사전 계산하는가
----------------------
recommendation_reason은 사용자가 매번 다르게 입력하는 나이·지역·거주상태를
반영해야 하므로 사전 계산 대상이 아닙니다(배포판 easy_explainer.py의
PrecomputedProvider가 런타임에 즉석으로 채웁니다).

나머지 필드(easy_summary/additional_checks/caution/used_chunk_ids)는
"정책 + 지역(사용 가능한 실제 공고) + 가능성 분류" 조합에만 의존하므로,
대표 프로필 여러 개를 실제로 돌려서 나오는 모든 조합을 캐시에 채웁니다.
캐시에 없는 조합이 배포 후 실제로 나오면, 앱은 기존 RAG 근거 기반 안전
fallback 문구로 자동 전환됩니다(에러 아님).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(APP_DIR))

from recommendation_engine import (  # noqa: E402
    POLICY_DB,
    UserProfile,
    recommend_policies,
)
from rag_retriever import PolicyRetriever  # noqa: E402
from easy_explainer import EasyExplainer, OllamaProvider  # noqa: E402


OLLAMA_MODEL = "gemma3:4b"
OLLAMA_BASE_URL = "http://localhost:11434"
OUTPUT_PATH = APP_DIR / "precomputed" / "llm_outputs.json"

# app.py의 RAG_REQUIRE_REAL_EVIDENCE=1 기본값과 동일한 필터를 적용합니다.
REQUIRE_REAL_EVIDENCE = True
SECTION_TYPES = ("eligibility", "income", "benefit", "application", "caution")

# app.py의 REGIONS/SIGUNGU_BY_REGION 전체를 복제하지 않고, 실제 공고 데이터가
# 존재할 가능성이 높은 대표 지역 몇 곳만 사용합니다. 정책이 전부 "전국"
# 대상이라 하드 필터에는 영향이 없고, RAG가 지역별로 다른 공고를 찾아올 때만
# 조합이 늘어납니다.
SAMPLE_REGIONS: list[tuple[str, str]] = [
    ("서울특별시", "강남구"),
    ("경기도", "수원시"),
    ("부산광역시", "해운대구"),
    ("인천광역시", "연수구"),
    ("대전광역시", "유성구"),
    ("광주광역시", "서구"),
    ("대구광역시", "수성구"),
    ("경상남도", "창원시"),
]

# 가능성 분류(app.py score_to_possibility)를 최대한 다양하게 끌어내기 위한
# 대표 프로필 아키타입입니다. 실제 서비스 화면과 동일한 UserProfile을 만들어
# 그대로 추천 -> 검색 -> LLM 파이프라인에 흘려보냅니다.
PROFILE_ARCHETYPES: list[dict] = [
    dict(
        label="저소득 무주택 자취생",
        birth_year=2000,
        owns_house=False,
        residence_status="월세",
        household_size=1,
        income_known=True,
        monthly_income=1_500_000,
    ),
    dict(
        label="소득 높은 무주택 직장인",
        birth_year=1995,
        owns_house=False,
        residence_status="전세",
        household_size=2,
        income_known=True,
        monthly_income=6_000_000,
    ),
    dict(
        label="소득 미확인",
        birth_year=1998,
        owns_house=None,
        residence_status="집 구하는 중",
        household_size=1,
        income_known=False,
        monthly_income=None,
    ),
    dict(
        label="고시원 거주 취약계층",
        birth_year=1985,
        owns_house=False,
        residence_status="고시원-기숙사",
        household_size=1,
        income_known=True,
        monthly_income=1_000_000,
    ),
    dict(
        label="주거취약시설 고령자",
        birth_year=1965,
        owns_house=False,
        residence_status="주거취약시설",
        household_size=1,
        income_known=False,
        monthly_income=None,
    ),
]


def score_to_possibility(score: float, profile: UserProfile) -> str:
    """app.py의 동일 함수와 반드시 같은 로직을 유지해야 캐시 키가 맞습니다."""
    has_unknown = profile.owns_house is None or not profile.income_known
    if score >= 70 and not has_unknown:
        return "가능성 높음"
    if score >= 35:
        return "추가 확인 필요"
    return "가능성 낮음"


def cache_key(policy_id: str, sido: str, possibility: str) -> str:
    return f"{policy_id}|{sido}|{possibility}"


def has_real_evidence(retrieval_result: dict) -> bool:
    evidence = retrieval_result.get("evidence", {})
    has_any_section = any(evidence.get(section) for section in SECTION_TYPES)
    is_actual = not bool(retrieval_result.get("is_mock_data", True))
    status_ok = retrieval_result.get("retrieval_status") in {"success", "partial"}
    return has_any_section and is_actual and status_ok


def main() -> None:
    retriever = PolicyRetriever(
        data_path=APP_DIR / "data",
        backend="keyword",
        data_mode="real",
    )
    print(f"[precompute] RAG data_mode={retriever.data_mode}, backend={retriever.backend_name}")

    explainer = EasyExplainer(
        provider=OllamaProvider(model_name=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL),
        max_retries=1,
        max_llm_policies=999,
        cache_enabled=False,
    )

    entries: dict[str, dict] = {}
    attempted = 0
    saved = 0
    skipped_duplicate = 0
    skipped_no_evidence = 0
    failed = 0

    for sido, sigungu in SAMPLE_REGIONS:
        for archetype in PROFILE_ARCHETYPES:
            profile = UserProfile(
                sido=sido,
                sigungu=sigungu,
                birth_year=archetype["birth_year"],
                owns_house=archetype["owns_house"],
                residence_status=archetype["residence_status"],
                household_size=archetype["household_size"],
                income_known=archetype["income_known"],
                monthly_income=archetype["monthly_income"],
            )

            matches = recommend_policies(profile)
            for rank, match in enumerate(matches, start=1):
                policy_id = match.policy.policy_id
                possibility = score_to_possibility(match.role_base_score, profile)
                key = cache_key(policy_id, sido, possibility)

                if key in entries:
                    skipped_duplicate += 1
                    continue

                retrieval_result = retriever.retrieve_policy_evidence(
                    policy_id, profile, top_k=1, min_score=0.0
                )

                if REQUIRE_REAL_EVIDENCE and not has_real_evidence(retrieval_result):
                    skipped_no_evidence += 1
                    continue

                attempted += 1
                print(
                    f"[precompute] ({attempted}) {policy_id} / {sido} / {possibility} "
                    f"<- {archetype['label']} ... ",
                    end="",
                    flush=True,
                )

                result = explainer.explain_policy(
                    match=match,
                    retrieval_result=retrieval_result,
                    user_profile=profile,
                    rank=rank,
                    possibility=possibility,
                    use_llm=True,
                )

                if result.get("generation_status") != "generated":
                    print(f"실패 ({result.get('generation_error', '')[:80]})")
                    failed += 1
                    continue

                entries[key] = {
                    "easy_summary": result["easy_summary"],
                    "additional_checks": result["additional_checks"],
                    "caution": result["caution"],
                    "used_chunk_ids": result["used_chunk_ids"],
                    "source_model": result.get("model", OLLAMA_MODEL),
                }
                saved += 1
                print("완료")

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_model": OLLAMA_MODEL,
        "source_backend": "keyword",
        "entries": entries,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    total_possible = len(POLICY_DB) * len(SAMPLE_REGIONS) * 3
    print("\n[precompute] 완료")
    print(f"  저장됨: {saved}")
    print(f"  실패: {failed}")
    print(f"  중복(스킵): {skipped_duplicate}")
    print(f"  근거 없음(스킵): {skipped_no_evidence}")
    print(f"  이론상 최대 조합(정책×지역×가능성): {total_possible}")
    print(f"  -> {OUTPUT_PATH}")
    print(
        "\n주의: 캐시에 없는 (정책, 지역, 가능성) 조합이 배포 후 실제로 나오면 "
        "에러 없이 RAG 근거 기반 안전 문구로 자동 대체됩니다."
    )


if __name__ == "__main__":
    main()
