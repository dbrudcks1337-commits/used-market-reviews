"""3단계: 라벨링용 2,000건 추출

정제된 64,083건 중 2,000건을 뽑아 라벨링한다.
- 앱별로 같은 수(약 667건)를 뽑아 앱 간 비교가 가능하게 한다.
- 별점 그대로 뽑으면 5점 리뷰가 절반 이상이라 부정·중립 예시가 부족해진다.
  그래서 앱마다 별점 구간을 나눠 뽑는다(층화 추출):
    1~2점 40% · 3점 20% · 4~5점 40%
  → 모델이 부정·중립도 충분히 배울 수 있게 한다.
- random_state를 고정해 언제 실행해도 같은 2,000건이 나온다.
"""
import pandas as pd

df = pd.read_csv("data/reviews_clean.csv")
df["score_band"] = pd.cut(df["score"], [0, 2, 3, 5], labels=["1~2점", "3점", "4~5점"])

PER_APP = {"당근": 667, "번개장터": 667, "중고나라": 666}
RATIO = {"1~2점": 0.4, "3점": 0.2, "4~5점": 0.4}

parts = []
for app, n_app in PER_APP.items():
    sub = df[df["app"] == app]
    for band, r in RATIO.items():
        pool = sub[sub["score_band"] == band]
        n = min(round(n_app * r), len(pool))
        parts.append(pool.sample(n=n, random_state=42))
sample = pd.concat(parts)

# 반올림 때문에 2,000건에서 모자라면 남은 리뷰에서 채운다
if len(sample) < 2000:
    rest = df.drop(sample.index)
    sample = pd.concat([sample, rest.sample(n=2000 - len(sample), random_state=42)])

sample = sample.sample(frac=1, random_state=42).reset_index(drop=True)  # 순서 섞기
sample.insert(0, "id", range(1, len(sample) + 1))
cols = ["id", "app", "content", "score", "at", "app_version", "review_id"]
sample[cols].to_csv("data/label_sample_2000.csv", index=False, encoding="utf-8-sig")

print(len(sample))
print(pd.crosstab(sample["app"], sample["score_band"]))
