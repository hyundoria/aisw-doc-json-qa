"""교사 질문 정리(select) / 교사 답과 맞추기(join) — 학습 데이터 ①→② 사이, ② 뒤 단계.
python qa_mix.py select PAGES q_all.jsonl s0.jsonl s1.jsonl ...
python qa_mix.py join PAGES q_all.jsonl ANS_DIR1,ANS_DIR2,... out.jsonl [exact] [clean] [anls=0.8]
  PAGES = ②(교사 풀이)가 본 쪽 JSON 폴더 (select 에서는 ①이 본 쪽)
  exact: ②의 답이 ①의 답과 글자까지 같을 때만 (기본은 ANLS 0.5 이상, anls=X 로 바꿈)
  clean: 사람을 묻는 질문인데 답에 직함·괄호(소속)가 붙은 것, 경로를 묻지 않는데 답에 > 가 있는 것을 뺌 (E38)
python qa_mix.py filter in.jsonl out.jsonl      이미 만든 학습 데이터에 clean 만 다시 적용"""
import json, re, sys, unicodedata, collections, random
PUNCT = re.compile(r'[\s\.,·∙‧:;!?\'"‘’“”「」『』\(\)\[\]<>〈〉《》~～\-–—]')
norm = lambda s: PUNCT.sub('', unicodedata.normalize('NFKC', s or '').lower())
def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]
def anls(x, y):
    a, b = norm(x), norm(y); d = lev(a, b) / max(len(a), len(b), 1); return 1 - d if d < .5 else 0.0
CJK = re.compile(r'[\u4e00-\u9fff]')          # 중국어가 섞인 질문
SENT = re.compile(r'(다|요|음|함|임)\.?$')        # 짧은 답이 아닌 문장
PERSON_Q = re.compile(r'누구|이름|성명|책임자|담당자|연사|강연자|발표자|좌장|사회자')
NOT_PERSON = re.compile(r'대상|기업|기관|업체|단체')   # "지원 대상은 누구인가", "대표자가 OO인 기업명" 은 사람 이름 질문이 아님
TITLE = re.compile(r'교수|과장|사무관|연구관|연구사|연구원|연구위원|국장|팀장|실장|부장|이사장|이사|장관|차관|주무관|위원장|위원|대표|센터장|원장|총장|박사|소장|본부장|관장|청장|처장|회장|단장|[()（）]')
def verbose(q, ans):
    return bool((PERSON_Q.search(q) and not NOT_PERSON.search(q) and TITLE.search(ans)) or ('>' in ans and '경로' not in q))
mode = sys.argv[1]
if mode == 'filter':
    rows = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]; keep = [r for r in rows if not verbose(r['question'], r['answer'])]
    with open(sys.argv[3], 'w') as fo:
        for r in keep: fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('filter', len(rows), '→', len(keep)); sys.exit(0)
PAGES = sys.argv[2]
pg = {}
def texts(k):
    if k not in pg: pg[k] = {b['id']: b.get('text') or '' for b in json.load(open(f'{PAGES}/{k}.json'))['blocks']}
    return pg[k]
if mode == 'select':
    out = sys.argv[3]; rows = [json.loads(l) for f in sys.argv[4:] for l in open(f) if l.strip()]
    META = re.compile(r'붙\s*임|어디에\s*(기술|적혀|나와|수록)|몇\s*쪽|제목')
    seen, contact, keep = set(), collections.Counter(), []
    for r in rows:
        k = r['key']; t = ''.join(texts(k)[e] for e in r['evidence'])
        if META.search(r['question']) or (k, norm(r['question'])) in seen: continue
        if '담당' in t and ('책임자' in t or '담당자' in t):
            if contact[k] >= 2: continue
            contact[k] += 1
        seen.add((k, norm(r['question']))); keep.append(r)
    with open(out, 'w') as fo:
        for i, r in enumerate(keep): fo.write(json.dumps(dict(r, qid=f'tr-{i:05d}'), ensure_ascii=False) + '\n')
    print('select', len(rows), '→', len(keep), '쪽', len({r['key'] for r in keep}))
else:
    Q = {r['qid']: r for r in map(json.loads, open(sys.argv[3]))}
    A = {}
    for d in sys.argv[4].split(','):
        for l in open(f'{d}/answers.jsonl'): r = json.loads(l); A[r['qid']] = r
    T = {}
    for d in sys.argv[4].split(','):
        for l in open(f'{d}/trace.jsonl'): r = json.loads(l); T[r['qid']] = r
    FL = sys.argv[6:]; EXACT = 'exact' in FL; CLEAN = 'clean' in FL
    TH = float(next((f.split('=')[1] for f in FL if f.startswith('anls=')), 0.5))
    c = collections.Counter(); out = open(sys.argv[5], 'w')
    for qid, q in Q.items():
        a = A.get(qid)
        if not a or not T.get(qid, {}).get('parse_ok'): c['답 없음/양식'] += 1; continue
        ev = [e for e in a['evidence'] if e in texts(q['key'])]
        na = norm(a['answer'])
        if not ev or len(ev) != len(a['evidence']): c['근거 없음/모르는 id'] += 1; continue
        if not na or len(na) > 40 or na not in norm(''.join(texts(q['key'])[e] for e in ev)): c['답이 근거 글자에 없음'] += 1; continue
        if anls(a['answer'], q['answer']) < TH: c['출제 답과 다름'] += 1; continue
        if EXACT and na != norm(q['answer']): c['출제 답과 글자 다름'] += 1; continue
        if CJK.search(q['question']) or SENT.search(a['answer'].strip()) or len(a['answer']) > 40: c['한자 섞인 질문/문장 답'] += 1; continue
        if CLEAN and verbose(q['question'], a['answer']): c['직함·소속·경로 덧붙은 답'] += 1; continue
        c['통과'] += 1
        out.write(json.dumps(dict(key=q['key'], question=q['question'], answer=a['answer'], evidence=ev, gen_answer=q['answer']), ensure_ascii=False) + '\n')
    print(dict(c))
