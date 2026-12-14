"""교사 모델(Qwen3-4B)로 train 쪽 JSON 에서 QA 학습용 질문 만들기 — 학습 데이터 ① 단계 (학습 때만 사용).
python qa_gen.py MODEL PAGES_DIR OUT.jsonl --shard i/n [--k 6] [--style general|general2|table|detail]
쪽마다 질문 k개 → 정답이 근거 블록 글자에 그대로 있는 것만 남김."""
import argparse, json, os, re, sys, time, unicodedata
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('pages'); ap.add_argument('out')
ap.add_argument('--shard', default='0/1'); ap.add_argument('--k', type=int, default=6); ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--style', default='general', choices=['general', 'general2', 'table', 'detail'])
a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
PUNCT = re.compile(r'[\s\.,·∙‧:;!?\'"‘’“”「」『』\(\)\[\]<>〈〉《》~～\-–—]')
norm = lambda s: PUNCT.sub('', unicodedata.normalize('NFKC', s or '').lower())
SYS = ('너는 공문서 독해 평가용 질문을 만드는 출제자다. 공문서 한 쪽의 구조화 JSON(blocks 마다 id·label·bbox·text, 표는 | 로 나뉜 칸)을 받는다.\n'
       '이 쪽에 적힌 사실을 묻는 질문을 {k}개 만들어 JSON 배열 하나로만 답한다:\n'
       '[{{"question": "<질문>", "answer": "<짧은 답>", "evidence": ["<답이 적힌 블록 id>"]}}, ...]\n'
       '- 답은 값·이름·기관명·날짜·기간·수량·비율·전화번호처럼 짧은 표현이고, 블록 text 에 적힌 글자 그대로 쓴다(단위 포함, 문장·조사·직함 없이).\n'
       '- 질문만 읽고 답이 하나로 정해지게 조건(기관·부서·직위·연도·항목 등)을 넣는다. 답 글자를 질문에 그대로 쓰지 않는다.\n'
       '- 여러 블록에서 고르게 묻고, 표가 있으면 표의 칸을 묻는 질문도 넣는다(담당자·전화번호·수치·일정 등).\n'
       '- 질문은 자연스러운 한국어 의문문으로 쓴다. 예: "OO과 담당 사무관은 누구인가?", "OO 사업의 총 사업비는 얼마인가?", "OO 행사는 언제 열리는가?"')
# 출제 유형 (E38): general = 처음 방식(어미 지정 없음), general2 = 처음 방식 + 어미 다양, table = 표의 행×열 교차 조회, detail = 수치·조건·비슷한 항목 구분. 모두 어미를 다양하게.
ENDS = '\n- 질문 끝맺음을 다양하게 쓴다(…은 무엇인가? / …은 몇 개인가? / …은 언제까지인가? / …은 어디인가? / …를 맡은 사람은? / …은 얼마인가? 등).'
STYLE = {
    'general': '',
    'general2': '',
    'table': ('\n- 이번에는 표(label 이 table 인 블록)만 묻는다. 행 머리와 열 머리를 둘 다 조건으로 넣어 한 칸을 정확히 가리키는 질문을 만든다'
              '(예: "2025년 OO 항목의 예산은 얼마인가?", "OO 과정의 교육 기간은 언제인가?"). 같은 표의 서로 다른 행·열을 고르게 묻는다.'),
    'detail': ('\n- 이번에는 헷갈리기 쉬운 사실을 묻는다: 비슷한 수치가 여러 개 있으면 조건(연도·항목·전년 대비 등)으로 하나를 가리키고, '
               '사람·기관이 여러 명이면 역할·부서·순서로 한 명을 가리킨다. 목록의 조건·기한·대상·금액도 묻는다.'),
}
SYS = SYS + ENDS + STYLE[a.style] if a.style != 'general' else SYS
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = 'left'
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map='auto').eval()
keys = sorted(f[:-5] for f in os.listdir(a.pages) if f.endswith('.json'))[si::sn]
fo = open(a.out, 'w'); t0 = time.time(); nq = nk = 0
for i in range(0, len(keys), a.bs):
    part = []
    for k in keys[i:i + a.bs]:
        page = json.load(open(f'{a.pages}/{k}.json'))
        if sum(len(b.get('text') or '') for b in page['blocks']) < 40: continue
        if a.style == 'table' and not any(b['label'] == 'table' and len(b.get('text') or '') > 40 for b in page['blocks']): continue
        part.append((k, page))
    if not part: continue
    txt = [tok.apply_chat_template([dict(role='system', content=SYS.format(k=a.k)), dict(role='user', content='JSON:\n' + json.dumps(p, ensure_ascii=False, separators=(',', ':')))],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, p in part]
    x = tok(txt, return_tensors='pt', padding=True, add_special_tokens=False).to(m.device)
    with torch.no_grad():
        o = m.generate(**x, max_new_tokens=160 * a.k, do_sample=False, pad_token_id=tok.pad_token_id)
    for (k, page), r in zip(part, tok.batch_decode(o[:, x['input_ids'].shape[1]:], skip_special_tokens=True)):
        mm = re.search(r'\[.*\]', r, re.S)
        try: items = json.loads(mm.group(0)) if mm else []
        except Exception: items = []
        texts = {b['id']: b.get('text') or '' for b in page['blocks']}
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict): continue
            q, ans, ev = it.get('question'), it.get('answer'), it.get('evidence')
            if not (isinstance(q, str) and isinstance(ans, str) and isinstance(ev, list) and ev and all(isinstance(e, str) and e in texts for e in ev)): continue
            na = norm(ans)
            if not na or len(na) > 40 or na not in norm(''.join(texts[e] for e in ev)) or na in norm(q): continue
            fo.write(json.dumps(dict(key=k, question=q.strip(), answer=ans.strip(), evidence=ev), ensure_ascii=False) + '\n'); nq += 1
        nk += 1
    fo.flush(); print(f'{i + len(part)}/{len(keys)} 쪽, 남은 질문 {nq}, {round(time.time() - t0)}초', flush=True)
print('done', nk, nq, round(time.time() - t0))
