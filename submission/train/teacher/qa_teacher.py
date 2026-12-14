"""교사 모델(Qwen3-4B)로 QA 풀기 — 학습 데이터 ② 단계 (학습 때만 사용, 실행 때는 쓰지 않음).
python qa_teacher.py MODEL QUESTIONS.jsonl TASK1_DIR OUT_DIR [--think] [--bs 8] [--resume]
--resume: OUT_DIR/answers.jsonl 에 이미 있는 qid 는 건너뛰고 이어 씀. 메모리가 모자라면 그 배치만 1문항씩 다시 풂.
제출본과 같은 시스템 프롬프트·질문 메시지(harness/qa_protocol.qa_user_msg)로 탐욕 생성, answers.jsonl + trace.jsonl."""
import argparse, json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
SUB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, SUB)   # submission/
from harness.qa_protocol import qa_user_msg, parse_qa
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('questions'); ap.add_argument('task1'); ap.add_argument('out')
ap.add_argument('--think', action='store_true'); ap.add_argument('--bs', type=int, default=8); ap.add_argument('--max_new', type=int, default=0)
ap.add_argument('--resume', action='store_true')
a = ap.parse_args()
system = open(os.path.join(SUB, 'prompts', 'qa_system.txt'), encoding='utf-8').read().strip()
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = 'left'
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map='auto').eval()
Q = [json.loads(l) for l in open(a.questions) if l.strip()]
os.makedirs(a.out, exist_ok=True)
done = set()
if a.resume and os.path.exists(f'{a.out}/answers.jsonl'):
    done = {json.loads(l)['qid'] for l in open(f'{a.out}/answers.jsonl') if l.strip()}
    Q = [q for q in Q if q['qid'] not in done]; print('resume: skip', len(done), 'left', len(Q), flush=True)
mode = 'a' if a.resume else 'w'; fa = open(f'{a.out}/answers.jsonl', mode); ft = open(f'{a.out}/trace.jsonl', mode)
mx = a.max_new or (3072 if a.think else 256); t0 = time.time()
for i in range(0, len(Q), a.bs):
    part = Q[i:i + a.bs]
    def run(part):
        txt = [tok.apply_chat_template([dict(role='system', content=system), dict(role='user', content=qa_user_msg(json.load(open(f"{a.task1}/{q['key']}.json")), q['question']))],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=a.think) for q in part]
        x = tok(txt, return_tensors='pt', padding=True, add_special_tokens=False).to(m.device)
        with torch.no_grad():
            o = m.generate(**x, max_new_tokens=mx, do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(o[:, x['input_ids'].shape[1]:], skip_special_tokens=True)
    try:
        outs = run(part)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache(); outs = []
        for q in part:
            try:
                outs += run([q])
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); outs.append('')
    for q, r in zip(part, outs):
        p = parse_qa(r)
        fa.write(json.dumps(dict(qid=q['qid'], answer=p['answer'], evidence=p['evidence']), ensure_ascii=False) + '\n')
        ft.write(json.dumps(dict(qid=q['qid'], parse_ok=p['parse_ok'], raw=r), ensure_ascii=False) + '\n')
    fa.flush(); ft.flush(); print(i + len(part), len(Q), round(time.time() - t0), flush=True)
print('done', round(time.time() - t0))
