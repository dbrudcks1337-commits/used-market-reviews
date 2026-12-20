"""2단계: 데이터 정제

입력 : data/reviews_raw.csv (구글 플레이 리뷰 원본 90,000건)
출력 : data/reviews_clean.csv, 단계별 제거 건수 출력

정제 규칙
  1) 리뷰 ID 중복 제거
  2) 앞뒤 공백 제거, 연속 공백·줄바꿈을 한 칸으로
  3) 같은 글자가 4번 이상 반복되면 3번으로 줄임 (ㅋㅋㅋㅋㅋㅋ → ㅋㅋㅋ)
  4) 한글이 한 글자도 없는 리뷰 제거 (영어만, 이모지만 등) → 한국어 모델(KoELECTRA)용
  5) 10자 이하 리뷰 제거 (과제 예시 기준: "좋아요", "굿" 처럼 정보가 거의 없는 글)
  6) 같은 앱에서 내용이 완전히 같은 리뷰 제거 (복사·도배 리뷰)
"""
import re

import pandas as pd

df = pd.read_csv("data/reviews_raw.csv")
log = [("원본", len(df))]

df = df.drop_duplicates("review_id")
log.append(("리뷰 ID 중복 제거", len(df)))

df["content"] = (df["content"].fillna("").astype(str)
                 .str.replace(r"\s+", " ", regex=True).str.strip()
                 .apply(lambda t: re.sub(r"(.)\1{3,}", r"\1\1\1", t)))

df = df[df["content"].str.contains(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", regex=True)]
log.append(("한글 없는 리뷰 제거", len(df)))

df = df[df["content"].str.len() > 10]
log.append(("10자 이하 제거", len(df)))

df = df.drop_duplicates(["app", "content"])
log.append(("같은 앱 내 동일 내용 제거", len(df)))

# 분석에 쓸 부가 정보
df["at"] = pd.to_datetime(df["at"])
df["year"] = df["at"].dt.year
df["month"] = df["at"].dt.to_period("M").astype(str)
df["length"] = df["content"].str.len()
df["has_reply"] = df["reply_content"].notna().astype(int)
df["major_version"] = df["app_version"].astype(str).str.extract(r"^(\d+)")[0]

df.to_csv("data/reviews_clean.csv", index=False, encoding="utf-8-sig")

print("단계별 남은 건수")
for step, n in log:
    print(f"  {step:<20} {n:>7,}")
print("\n앱별 정제 후 건수")
print(df["app"].value_counts().to_string())
pd.DataFrame(log, columns=["step", "rows"]).to_csv("data/clean_log.csv", index=False, encoding="utf-8-sig")
