"""EDA + 예측 결과 분석 그림 생성 (result/predictions_all.csv 필요)"""
import json, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#333333",
                     "xtick.color": "#555555", "ytick.color": "#555555",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "font.size": 11})
APPS = ["당근", "번개장터", "중고나라"]
APP_C = {"당근": "#f47230", "번개장터": "#257de0", "중고나라": "#00b894"}
LABS = ["긍정", "부정", "중립", "관계없음"]
LAB_C = {"긍정": "#257de0", "부정": "#f47230", "중립": "#9c9c9c", "관계없음": "#d4d4d4"}
OUT = "figs/"
import os; os.makedirs(OUT, exist_ok=True)
S = {}  # 보고서용 숫자

raw = pd.read_csv("data/reviews_raw.csv")
clean = pd.read_csv("data/reviews_clean.csv", dtype={"review_id": str})
pred = pd.read_csv("result/predictions_all.csv", dtype={"review_id": str})
d = clean.merge(pred, on="review_id", how="left")
assert d["pred"].notna().all(), d["pred"].isna().sum()
d["at"] = pd.to_datetime(d["at"])
lab = pd.read_csv("data/labeled_checked.csv")

def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT + name, dpi=170); plt.close(fig)

# 1. 연도별 리뷰 수 (정제 후)
yr = d.groupby(["year", "app"]).size().unstack(fill_value=0).reindex(columns=APPS)
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.27
for i, a in enumerate(APPS):
    ax.bar(yr.index + (i - 1) * w, yr[a], width=w - 0.03, color=APP_C[a], label=a)
ax.set(title="연도별 리뷰 수 (정제 후 64,083건)", xlabel="작성 연도", ylabel="리뷰 수")
ax.set_xticks(yr.index); ax.legend(frameon=False)
save(fig, "eda_year.png"); S["year"] = yr.to_dict()

# 2. 별점 분포
sc = raw.groupby("app")["score"].value_counts(normalize=True).unstack().reindex(APPS) * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
for i, a in enumerate(APPS):
    ax.bar(sc.columns + (i - 1) * w, sc.loc[a], width=w - 0.03, color=APP_C[a], label=a)
ax.set(title="앱별 별점 분포 (원본 90,000건)", xlabel="별점", ylabel="비율 (%)")
ax.set_xticks([1, 2, 3, 4, 5]); ax.legend(frameon=False)
save(fig, "eda_score.png"); S["score_pct"] = sc.round(1).to_dict()

# 3. 길이 분포
fig, ax = plt.subplots(figsize=(9, 3.8))
bins = np.arange(10, 501, 10)
for a in APPS:
    ax.hist(d.loc[d.app == a, "length"].clip(upper=500), bins=bins, histtype="step", lw=2, color=APP_C[a], label=a)
ax.set(title="리뷰 길이 분포 (정제 후, 500자 이상은 500에 합침)", xlabel="글자 수", ylabel="리뷰 수")
ax.legend(frameon=False)
save(fig, "eda_length.png")
S["len_median"] = d.groupby("app")["length"].median().to_dict()
S["len_all_median"] = float(d["length"].median())

# 4. 라벨 분포 + AI/본인 일치
cnt = lab["label"].value_counts().reindex(LABS)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
axes[0].barh(LABS[::-1], cnt[LABS[::-1]], color=[LAB_C[l] for l in LABS[::-1]])
for y, v in enumerate(cnt[LABS[::-1]]):
    axes[0].text(v + 15, y, f"{v:,}", va="center", fontsize=10)
axes[0].set(title="검수 후 라벨 분포 (2,000건)", xlabel="건수"); axes[0].grid(axis="y", visible=False)
cm = pd.crosstab(lab["ai_label"], lab["label"]).reindex(index=LABS, columns=LABS, fill_value=0)
axes[1].imshow(cm.values, cmap="Blues"); axes[1].grid(False)
axes[1].set_xticks(range(4), LABS); axes[1].set_yticks(range(4), LABS)
axes[1].set(xlabel="본인 검수 라벨", ylabel="AI 1차 라벨", title="AI 1차 라벨 → 본인 검수")
for i in range(4):
    for j in range(4):
        v = cm.values[i, j]
        axes[1].text(j, i, v, ha="center", va="center", color="white" if v > 300 else "#222", fontsize=10)
save(fig, "label_check.png")
S["label_cnt"] = cnt.to_dict(); S["changed"] = int(lab["changed"].sum())
S["agree"] = round(float((lab["ai_label"] == lab["label"]).mean()) * 100, 1)
S["app_label"] = pd.crosstab(lab["app"], lab["label"]).to_dict()

# 5. 앱별 예측 감성 비율 (100% 누적 막대)
share = pd.crosstab(d["app"], d["pred"], normalize="index").reindex(index=APPS, columns=LABS) * 100
fig, ax = plt.subplots(figsize=(9, 3.4))
left = np.zeros(3)
for l in LABS:
    ax.barh(APPS[::-1], share[l][::-1], left=left[::-1], color=LAB_C[l], label=l, edgecolor="white", linewidth=2)
    for k, a in enumerate(APPS):
        v = share.loc[a, l]
        if v > 6:
            ax.text(left[k] + v / 2, 2 - k, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if l in ("긍정", "부정") else "#222")
    left += share[l].values
ax.set(xlim=(0, 100), xlabel="비율 (%)", title="앱별 감성 비율 (KoELECTRA 예측, 64,083건)")
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22)); ax.grid(axis="y", visible=False)
save(fig, "sent_by_app.png"); S["share"] = share.round(1).to_dict()
S["pred_cnt"] = d["pred"].value_counts().to_dict()

# 6. 연도별 부정 비율
neg = d.assign(neg=d["pred"] == "부정").groupby(["year", "app"]).agg(r=("neg", "mean"), n=("neg", "size")).reset_index()
neg = neg[neg["n"] >= 100]
fig, ax = plt.subplots(figsize=(9, 3.8))
for a in APPS:
    t = neg[neg.app == a]
    ax.plot(t["year"], t["r"] * 100, marker="o", lw=2, ms=6, color=APP_C[a], label=a)
ax.set(title="연도별 부정 리뷰 비율 (리뷰 100건 이상인 연도만)", xlabel="작성 연도", ylabel="부정 비율 (%)", ylim=(0, 100))
ax.set_xticks(sorted(neg["year"].unique())); ax.legend(frameon=False, loc="upper left")
save(fig, "neg_by_year.png")
S["neg_year"] = {a: {int(r.year): round(r.r * 100, 1) for r in neg[neg.app == a].itertuples()} for a in APPS}

# 7. 별점 × 감성
ct = pd.crosstab(d["score"], d["pred"], normalize="index").reindex(columns=LABS) * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
left = np.zeros(5)
for l in LABS:
    ax.barh([f"{s}점" for s in ct.index[::-1]], ct[l][::-1], left=left[::-1], color=LAB_C[l], label=l, edgecolor="white", linewidth=2)
    for k, s in enumerate(ct.index):
        v = ct.loc[s, l]
        if v > 7:
            ax.text(left[k] + v / 2, 4 - k, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if l in ("긍정", "부정") else "#222")
    left += ct[l].values
ax.set(xlim=(0, 100), xlabel="비율 (%)", title="별점별 예측 감성 (별점과 글 내용이 어긋나는 리뷰)")
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2)); ax.grid(axis="y", visible=False)
save(fig, "score_vs_sent.png"); S["score_sent"] = ct.round(1).to_dict()
mis = d[((d.score >= 4) & (d.pred == "부정")) | ((d.score <= 2) & (d.pred == "긍정"))]
S["mismatch_n"] = len(mis); S["hi_neg"] = int(((d.score >= 4) & (d.pred == "부정")).sum())
S["lo_pos"] = int(((d.score <= 2) & (d.pred == "긍정")).sum())
ex = d[(d.score == 5) & (d.pred == "부정") & (d.prob > 0.97) & (d.length.between(20, 60))].sample(8, random_state=1)
S["hi_neg_ex"] = ex[["app", "content"]].values.tolist()

# 8. 감성별 개발사 답변률
rr = d.groupby(["app", "pred"])["has_reply"].mean().unstack().reindex(index=APPS, columns=["긍정", "부정", "중립"]) * 100
fig, ax = plt.subplots(figsize=(9, 3.6))
for i, l in enumerate(["긍정", "부정", "중립"]):
    ax.bar(np.arange(3) + (i - 1) * w, rr[l], width=w - 0.03, color=LAB_C[l], label=l)
    for k, v in enumerate(rr[l]):
        ax.text(k + (i - 1) * w, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color="#333")
ax.set_xticks(range(3), APPS); ax.set(ylabel="답변률 (%)", ylim=(0, 105), title="감성별 개발사 답변률")
ax.legend(frameon=False, ncol=3)
save(fig, "reply_rate.png"); S["reply"] = rr.round(1).to_dict()
S["reply_all"] = (d.groupby("app")["has_reply"].mean() * 100).round(1).to_dict()

# 9. 학습 곡선 다시 그리기 (한글 폰트)
h = pd.read_csv("result/koelectra_epochs.csv")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(h.epoch, h.train_loss, marker="o", lw=2, color="#257de0", label="학습 loss")
axes[0].plot(h.epoch, h.valid_loss, marker="o", lw=2, color="#f47230", label="검증 loss")
axes[0].set(title="epoch별 loss", xlabel="epoch", ylabel="loss", xticks=h.epoch, ylim=(0, None)); axes[0].legend(frameon=False)
axes[1].plot(h.epoch, h.train_acc, marker="o", lw=2, color="#257de0", label="학습 정확도")
axes[1].plot(h.epoch, h.valid_acc, marker="o", lw=2, color="#f47230", label="검증 정확도")
axes[1].plot(h.epoch, h.valid_macro_f1, marker="o", lw=2, ls="--", color="#00b894", label="검증 Macro-F1")
axes[1].set(title="epoch별 정확도", xlabel="epoch", ylabel="점수", xticks=h.epoch, ylim=(0.5, 1.0)); axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.55))
save(fig, "train_curve.png")
m = json.load(open("result/koelectra_test_metrics.json"))
cmt = np.array(m["confusion_matrix"])
fig, ax = plt.subplots(figsize=(4.6, 4)); ax.imshow(cmt, cmap="Blues"); ax.grid(False)
ax.set_xticks(range(4), LABS); ax.set_yticks(range(4), LABS)
ax.set(xlabel="예측", ylabel="정답", title="테스트 혼동행렬 (200건)")
for i in range(4):
    for j in range(4):
        ax.text(j, i, cmt[i, j], ha="center", va="center", color="white" if cmt[i, j] > 50 else "#222")
save(fig, "test_cm.png")

d.to_csv("data/reviews_pred.csv", index=False, encoding="utf-8-sig")
json.dump(S, open("figs/stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: S[k] for k in ["share", "pred_cnt", "neg_year", "reply", "reply_all", "mismatch_n", "hi_neg", "lo_pos", "len_median", "agree", "changed"]}, ensure_ascii=False, indent=1))
for e in S["hi_neg_ex"]: print(e)
