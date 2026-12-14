"""Task 2 (QA) 어댑터 학습 데이터 만들기: train 쪽 JSON + 교사 모델이 만든 질문·답 → 실행 때와 같은 대화 문자열.

데이터 출처 (보고서에 적음): train 413쪽만 쓴다(val 은 평가 전용, test 는 쓰지 않음).
  1) 쪽 JSON: train 쪽에 정답 블록(bbox·라벨) + 제출 OCR(engines/ocr.py)로 읽은 글자 (실행 때 Qwen 이 받는 쪽 JSON 과 같은 형식).
  2) 교사 모델 Qwen/Qwen3-4B (공개 모델, 학습 때만 서버에서 사용, 실행 때는 쓰지 않음):
     ① 쪽마다 질문·짧은 답·근거 블록을 만들게 하고 답이 근거 블록 글자에 그대로 있는 것만 남김
     ② 같은 교사가 제출본과 같은 QA 프롬프트(prompts/qa_system.txt)로 그 질문에 다시 답함
     ③ ①과 ②의 답이 맞고 ②의 답이 ②의 근거 블록 글자에 그대로 있는 것만 학습에 씀(목표 = ②의 응답 = 교사 출력 증류)

python submission/train/train_qa.py prep --qa <교사 답 jsonl> --pages <train 쪽 JSON 폴더> [--work work/qa]
  입력 jsonl 한 줄: {"key", "question", "answer", "evidence": ["b3"]}  (위 ③을 통과한 교사 답)
  → work/qa/train.jsonl {"key", "prompt", "completion"}  (prompt = 실행 때 harness/agent.py 가 만드는 것과 같은 문자열)
학습은 Task 1 과 같은 루프를 쓴다:
python submission/train/train_agent.py train --work work/qa --epochs 2 --out work/qa_out  → work/qa_out/ep2 를 submission/weights/agent/qa/ 로 복사
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 키트 폴더
SUB = os.path.join(ROOT, 'submission')
sys.path.insert(0, SUB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep'])
    ap.add_argument('--qa', required=True)
    ap.add_argument('--pages', required=True)
    ap.add_argument('--pred_pages', default=None, help='"pages": "pred" 인 줄에 쓸 쪽 폴더 (train 쪽 Task 1 예측 JSON, teacher/pred_pages.py)')
    ap.add_argument('--work', default=os.path.join(ROOT, 'work', 'qa'))
    ap.add_argument('--fmt', default='json', help='입력 형식 (harness/qa_protocol.QA_INPUTS). 실행 때 agent_config.json 의 qa_input 과 같게')
    ap.add_argument('--evidence_first', action='store_true', help='목표 응답을 {"evidence", "answer"} 순서로')
    ap.add_argument('--system', default=None, help='시스템 프롬프트 파일 (기본: 제출본 prompts/qa_system.txt). 실행 때와 같게')
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from harness.agent import system_prompt
    from harness.qa_protocol import QA_SYSTEM, qa_user_msg
    from train_agent import _turn
    tok = AutoTokenizer.from_pretrained(os.environ.get('AISW_QWEN') or 'Qwen/Qwen3-0.6B')
    system = open(a.system, encoding='utf-8').read().strip() if a.system else system_prompt(SUB, 'qa', QA_SYSTEM)   # 실행 때와 같은 시스템 프롬프트
    os.makedirs(a.work, exist_ok=True)
    rows = [json.loads(l) for l in open(a.qa, encoding='utf-8') if l.strip()]
    pages, n = {}, 0
    with open(os.path.join(a.work, 'train.jsonl'), 'w', encoding='utf-8') as fo:
        for r in rows:
            pdir = r.get('pages') or a.pages          # 줄마다 쪽 폴더를 따로 줄 수 있음 (정답 블록 쪽 / 예측 쪽 섞기)
            if pdir == 'pred':
                assert a.pred_pages, '"pages": "pred" 인 줄이 있으면 --pred_pages 가 필요'
                pdir = a.pred_pages
            if (pdir, r['key']) not in pages:
                pages[(pdir, r['key'])] = json.load(open(os.path.join(pdir, r['key'] + '.json'), encoding='utf-8'))
            msgs = [dict(role='system', content=system), dict(role='user', content=qa_user_msg(pages[(pdir, r['key'])], r['question'], a.fmt))]
            tgt = dict(evidence=r['evidence'], answer=r['answer']) if a.evidence_first else dict(answer=r['answer'], evidence=r['evidence'])
            reply = dict(role='assistant', content=json.dumps(tgt, ensure_ascii=False))
            p, c = _turn(tok, msgs, reply, None)
            evl = {b.get('id'): b.get('label') for b in pages[(pdir, r['key'])]['blocks']}
            fo.write(json.dumps(dict(key=r['key'], turn='qa', prompt=p, completion=c, ev_label=evl.get((r['evidence'] or [None])[0])), ensure_ascii=False) + '\n'); n += 1
    print(f'[qa prep] {n} examples from {len(pages)} pages → {a.work}/train.jsonl')


if __name__ == '__main__':
    sys.exit(main())
