import glob, pandas as pd
names = {1:'긍정', 2:'부정', 3:'중립', 4:'관계없음'}
lab = {}
for f in sorted(glob.glob('labels/b*.txt')):
    for tok in open(f, encoding='utf-8').read().split():
        i, c = tok.split(':'); lab[int(i)] = int(c)
s = pd.read_csv('data/label_sample_2000.csv')
missing = sorted(set(s['id']) - set(lab))
print('labeled', len(lab), 'missing', len(missing), missing[:20])
s['ai_label'] = s['id'].map(lab).map(names)
s[['id','app','content','ai_label','score','at','app_version','review_id']].to_csv(
    'data/label_sample_ai.csv', index=False, encoding='utf-8-sig')
print(s['ai_label'].value_counts())
print(pd.crosstab(s['score'], s['ai_label']))
