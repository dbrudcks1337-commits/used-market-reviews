"""부정 리뷰 LDA 토픽 모델링 + 키워드 동시출현 네트워크"""
import json, re, collections, itertools, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import networkx as nx
from kiwipiepy import Kiwi
from gensim import corpora, models
from gensim.models import CoherenceModel

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 11})
APPS = ["당근", "번개장터", "중고나라"]
APP_C = {"당근": "#f47230", "번개장터": "#257de0", "중고나라": "#00b894"}

d = pd.read_csv("data/reviews_pred.csv", dtype={"review_id": str})
neg = d[d["pred"] == "부정"].copy()
kiwi = Kiwi()
STOP = set("""앱 어플 어플리케이션 거 것 수 때 중 번 좀 등 더 왜 이 그 저 제 내 저희 진짜 정말 너무 계속 그냥 다시 지금 이번 요즘
자꾸 항상 하나 뭐 분 사람 생각 사용 이용 당근 당근마켓 번개장터 번장 중고나라 중고 마켓 장터 문제 경우 이유 정도 부분 개
안 못 잘 다 또 함 해 함 하 되 되다 있 없 같 보 때문 이거 그거 여기 거기 말 일 날 년 달 시간 처음 이상 하루 오늘 확인""".split())

def toks(t):
    out = []
    for tk in kiwi.tokenize(str(t)):
        if tk.tag in ("NNG", "NNP", "SL") and len(tk.form) >= 2:
            w = tk.form.lower()
            if w not in STOP:
                out.append(w)
    return out

neg["tok"] = [toks(t) for t in neg["content"]]
neg = neg[neg["tok"].str.len() >= 2]
print("부정 리뷰(토큰 2개 이상):", len(neg))

# LDA
dic = corpora.Dictionary(neg["tok"])
dic.filter_extremes(no_below=20, no_above=0.3)
corpus = [dic.doc2bow(t) for t in neg["tok"]]
res = {}
for k in [5, 6, 7, 8]:
    lda = models.LdaModel(corpus, num_topics=k, id2word=dic, passes=8, random_state=42, alpha="auto")
    c = CoherenceModel(model=lda, texts=list(neg["tok"]), dictionary=dic, coherence="c_v").get_coherence()
    res[k] = (c, lda); print("k", k, "coherence", round(c, 4))
best_k = max(res, key=lambda k: res[k][0])
lda = res[best_k][1]
topics = {i: [w for w, _ in lda.show_topic(i, 10)] for i in range(best_k)}
dom = [max(lda.get_document_topics(b, minimum_probability=0), key=lambda x: x[1])[0] for b in corpus]
neg["topic"] = dom
share = pd.crosstab(neg["topic"], neg["app"], normalize="columns").reindex(columns=APPS) * 100
for i in range(best_k):
    print(i, topics[i], share.loc[i].round(1).tolist())
# 토픽별 대표 리뷰
reps = {}
for i in range(best_k):
    t = neg[(neg.topic == i) & neg.content.str.len().between(25, 70)]
    reps[i] = t.sample(min(3, len(t)), random_state=0)[["app", "content"]].values.tolist()
json.dump({"best_k": best_k, "coherence": {k: round(v[0], 4) for k, v in res.items()},
           "topics": topics, "share": share.round(1).to_dict(), "reps": reps,
           "n_docs": len(neg), "topic_n": neg["topic"].value_counts().to_dict()},
          open("figs/topics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)

# 토픽 x 앱 비율 그림 (제목은 나중에 붙인 이름 사용 → topics_named.json 있으면)
try:
    names = json.load(open("figs/topic_names.json", encoding="utf-8"))
except FileNotFoundError:
    names = {str(i): f"토픽{i+1}: " + "·".join(topics[i][:3]) for i in range(best_k)}
order = share.mean(axis=1).sort_values().index
fig, ax = plt.subplots(figsize=(9.5, 0.55 * best_k + 1.6))
h = 0.26
for j, a in enumerate(APPS):
    ax.barh(np.arange(len(order)) + (1 - j) * h, share.loc[order, a], height=h - 0.03, color=APP_C[a], label=a)
ax.set_yticks(range(len(order)), [names[str(i)] for i in order])
ax.set(xlabel="앱 안에서 차지하는 비율 (%)", title=f"부정 리뷰 토픽 (LDA, k={best_k}) — 앱별 비중")
ax.legend(frameon=False, loc="lower right"); ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("figs/topic_share.png", dpi=170); plt.close(fig)

# 키워드 네트워크: 부정 리뷰 상위 40개 명사, 같은 리뷰 동시출현
freq = collections.Counter(w for t in neg["tok"] for w in set(t))
top = [w for w, _ in freq.most_common(40)]
co = collections.Counter()
for t in neg["tok"]:
    s = sorted(set(t) & set(top))
    for a, b in itertools.combinations(s, 2):
        co[(a, b)] += 1
G = nx.Graph()
for w in top: G.add_node(w, n=freq[w])
for (a, b), c in co.most_common(90): G.add_edge(a, b, w=c)
G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
comm = nx.algorithms.community.greedy_modularity_communities(G, weight="w")
cid = {n: i for i, c in enumerate(comm) for n in c}
pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ee7fac"]
pos = nx.spring_layout(G, weight="w", k=0.9, seed=7, iterations=200)
fig, ax = plt.subplots(figsize=(11, 8.5))
mw = max(nx.get_edge_attributes(G, "w").values())
nx.draw_networkx_edges(G, pos, ax=ax, width=[0.6 + 4 * G[a][b]["w"] / mw for a, b in G.edges], edge_color="#bdbdbd", alpha=0.8)
mn = max(freq[n] for n in G)
nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[250 + 2600 * freq[n] / mn for n in G],
                       node_color=[pal[cid[n] % len(pal)] for n in G], alpha=0.9, linewidths=2, edgecolors="white")
nx.draw_networkx_labels(G, pos, ax=ax, font_family="Noto Sans CJK JP", font_size=11)
ax.set_title("부정 리뷰 키워드 동시출현 네트워크 (상위 40개 명사, 연결 상위 90개, 색 = 커뮤니티)", fontsize=13)
ax.axis("off"); fig.tight_layout(); fig.savefig("figs/keyword_network.png", dpi=170); plt.close(fig)
json.dump({"top": [(w, freq[w]) for w in top[:25]], "communities": [sorted(c, key=lambda w: -freq[w]) for c in comm],
           "edges": [(a, b, c) for (a, b), c in co.most_common(15)]},
          open("figs/network.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 앱별 부정 키워드 상위 10 (앱 간 비교: 해당 앱 비율 / 전체 비율)
rows = {}
for a in APPS:
    sub = neg[neg.app == a]; f = collections.Counter(w for t in sub["tok"] for w in set(t))
    rows[a] = [(w, round(c / len(sub) * 100, 1)) for w, c in f.most_common(12)]
json.dump(rows, open("figs/app_keywords.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rows, ensure_ascii=False))
print(json.load(open("figs/network.json"))["communities"])
