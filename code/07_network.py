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
pos = nx.kamada_kawai_layout(G)
pos = nx.spring_layout(G, pos=pos, k=1.6, seed=7, iterations=60)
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
