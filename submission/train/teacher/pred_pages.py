"""train 쪽의 '실행 때와 비슷한' 쪽 JSON 만들기 — QA 교사 풀이(②)·학생 입력용 (학습 때만, E38).
train_agent.py prep --splits train --cv <교차 학습 DLA> 가 만든 대화의 마지막(final) 응답 = 그 문서를 안 본 DLA + 제출 OCR 로 만든 쪽 JSON.
(Task 1 실행 때 Qwen 이 쓰는 쪽 JSON 과 같은 내용: 도구 반환값 그대로, 정답 블록이 아니라 예측 블록)
python pred_pages.py WORK/train.jsonl OUT_DIR"""
import json, os, re, sys
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True); n = 0
for l in open(src, encoding='utf-8'):
    r = json.loads(l)
    if r.get('turn') != 'final' or '#' in r['key']:
        continue
    c = re.sub(r'<\|im_end\|>\s*$', '', r['completion']).strip()
    page = json.loads(c[c.index('{'):c.rindex('}') + 1])
    json.dump(page, open(os.path.join(out, r['key'] + '.json'), 'w', encoding='utf-8'), ensure_ascii=False); n += 1
print('pages', n, '→', out)
