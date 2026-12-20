"""
중고거래 앱 3사(당근, 번개장터, 중고나라) 구글 플레이 리뷰 수집기

실행 방법 (명령 창):
    py -m pip install google-play-scraper pandas
    py crawl_reviews.py

결과:
    reviews_raw.csv  (앱별 리뷰를 모두 합친 원본 데이터)
    진행 중에도 5,000건마다 중간 저장하므로, 중간에 멈춰도 그때까지 모은 건 남아요.
"""
import time

import pandas as pd
from google_play_scraper import Sort, reviews, search

# 앱별 목표 수집 건수 (정제 후 5만 건 이상 남도록 넉넉하게)
TARGET_PER_APP = 30000

# 앱 이름 → 구글 플레이 앱 ID (모르면 None: 이름으로 검색해서 찾음)
APPS = {
    "당근": "com.towneers.www",
    "번개장터": "kr.co.quicket",
    "중고나라": "com.elz.secondhandstore",
}

OUT = "reviews_raw.csv"


def find_app_id(name):
    """앱 ID를 모를 때 구글 플레이 검색으로 찾는다."""
    results = search(name, lang="ko", country="kr", n_hits=5)
    for r in results:
        print(f"   검색 결과: {r['title']}  ({r['appId']})")
    for r in results:
        if name in r["title"]:
            return r["appId"]
    raise RuntimeError(f"'{name}' 앱을 찾지 못했어요. 위 검색 결과에서 앱 ID를 골라 APPS에 직접 넣어 주세요.")


def crawl(app_name, app_id, target):
    """최신순으로 리뷰를 200건씩 이어 받아 target 건까지 모은다."""
    rows, token = [], None
    while len(rows) < target:
        try:
            batch, token = reviews(
                app_id, lang="ko", country="kr", sort=Sort.NEWEST,
                count=200, continuation_token=token,
            )
        except Exception as e:  # 일시적인 오류는 잠깐 쉬고 다시 시도
            print(f"   오류: {e} → 10초 뒤 다시 시도")
            time.sleep(10)
            continue
        if not batch:
            break
        for r in batch:
            rows.append({
                "app": app_name,
                "review_id": r["reviewId"],
                "content": r["content"],
                "score": r["score"],                     # 별점 1~5
                "thumbs_up": r["thumbsUpCount"],         # 공감 수
                "app_version": r.get("reviewCreatedVersion") or r.get("appVersion"),
                "at": r["at"],                           # 작성 일시
                "reply_content": r.get("replyContent"),  # 개발사 답변
                "replied_at": r.get("repliedAt"),
            })
        print(f"   {app_name}: {len(rows):,}건")
        if token is None:  # 더 이상 리뷰가 없음
            break
        time.sleep(0.5)    # 서버에 부담을 주지 않도록 잠깐 쉼
    return rows


def main():
    all_rows = []
    for name, app_id in APPS.items():
        print(f"\n[{name}] 수집 시작")
        if app_id is None:
            app_id = find_app_id(name)
        print(f"   앱 ID: {app_id}")
        all_rows += crawl(name, app_id, TARGET_PER_APP)
        pd.DataFrame(all_rows).to_csv(OUT, index=False, encoding="utf-8-sig")  # 앱마다 중간 저장
        print(f"   → 지금까지 {len(all_rows):,}건 저장 ({OUT})")

    df = pd.DataFrame(all_rows).drop_duplicates("review_id")
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print("\n=== 완료 ===")
    print(df["app"].value_counts())
    print(f"총 {len(df):,}건 → {OUT}")


if __name__ == "__main__":
    main()
