# 학습 코드 (자유 형식)

학습 방법은 자유입니다. 제공된 harness·engines 는 아래 위치의 가중치를 읽습니다(내부 구현을 바꾸면 달라질 수 있음).

| 엔진 | 가중치 위치 | 불러오는 코드 |
|---|---|---|
| DLA | `weights/dla/` | `engines/dla.py` |
| OCR | `weights/ocr/` | `engines/ocr.py` |
| Qwen 어댑터 | `weights/agent/` (Task 2 용은 `weights/agent/qa/`) | `harness/agent.py` (PEFT 어댑터 형식) |

- 데이터: `data/train`, `data/val` (`images/`, `pdf/`, `dla/`). OCR 정답은 `pdf/` 의 글자 레이어에서 만들 수 있습니다.
- Qwen 학습 대화는 실행 때 쓰는 대화 형식(`harness/protocol.py`, `harness/tools.py`)과 같게 만드세요.

## 제출 가중치를 다시 만드는 순서 (이 제출물에서 실제로 쓴 설정)

키트 폴더에서 실행합니다. Qwen 은 `AISW_QWEN=<Qwen3-0.6B 폴더>` 로 지정합니다.
학습 코드만 쓰는 추가 패키지: `rapidfuzz` (train_ocr.py 의 CER 계산). 실행(qa1.sh·qa2.sh)에는 필요 없습니다.

1. **DLA** (YOLO11n → 문서 라벨 7종): `python submission/train/train_dla.py` (기본값 = 80 epoch, imgsz 1280, batch 6)
   → `weights/dla/best.pt` (로컬 경로는 `strip_paths` 로 지움)
2. **OCR** (EasyOCR korean_g2 → `aisw_ko`): `python submission/train/train_ocr.py prep --lead_ext [--gpu]` 후 `python submission/train/train_ocr.py train --epochs 12`
   (`--lead_ext`: 글줄 상자를 줄 앞 기호까지 넓혀 기호도 정답에 넣음 — 실행 때 `engines/ocr.py` 의 `LEAD_EXT` 와 같은 함수 `extend_boxes`)
   → `weights/ocr/aisw_ko.{pth,yaml,py}`
3. **교차 학습 DLA** (Qwen 학습 대화용): train 문서 226개를 113개씩 두 묶음으로 나눠 `CV/fold0.txt`, `CV/fold1.txt` (문서 id, 줄마다 하나)에 적고,
   `python submission/train/train_dla.py --exclude CV/fold{i}.txt --out CV/w{i}/best.pt --work work/dla_cv{i}` (i = 0, 1)
4. **Qwen 어댑터**:
   `python submission/train/train_agent.py prep --splits train --cv CV --work work/agent`
   `python submission/train/train_agent.py train --work work/agent --epochs 2` → `weights/agent/`
   (P100 16GB 에서 fp32 로 약 78분. 3·4 epoch, 라벨 가중 `--label_w`·라벨 흔들기 `--flip` 은 val 에서 나아지지 않아 쓰지 않음)

5. **Task 2 (QA) 어댑터** — 공개 모델 Qwen/Qwen3-4B 를 교사로 쓴 증류 (교사는 학습 때만 쓰고 실행 때는 쓰지 않음):
   쪽 JSON 폴더 `PAGES` = train 413쪽의 정답 블록(bbox·라벨) + 제출 OCR(`engines/ocr.py`)이 읽은 글자 (실행 때 Qwen 이 받는 쪽 JSON 과 같은 형식)
   - ① 질문 만들기: `python submission/train/teacher/qa_gen.py <Qwen3-4B> PAGES s{i}.jsonl --shard {i}/4 --k 8` (i = 0..3, GPU 4개에 나눔)
     → 쪽마다 질문·짧은 답·근거 블록, 답이 근거 블록 글자에 그대로 있는 것만 남김 (2701개)
   - 정리: `python submission/train/teacher/qa_mix.py select PAGES q_all.jsonl s0.jsonl s1.jsonl s2.jsonl s3.jsonl`
     → 메타 질문(붙임·쪽수·제목) 빼기, 중복 빼기, 연락처 표 질문은 쪽마다 2개까지 (2338개, 401쪽)
   - ② 교사가 다시 답하기 (제출본과 같은 `prompts/qa_system.txt`·질문 메시지, 탐욕 생성):
     `python submission/train/teacher/qa_teacher.py <Qwen3-4B> q_all.jsonl PAGES ans`
   - ③ 맞추기: `python submission/train/teacher/qa_mix.py join PAGES q_all.jsonl ans train_qa.jsonl exact`
     → ②의 답이 양식을 지키고, 근거 블록 글자에 그대로 있고, ①의 답과 글자까지 같음(`exact`), 질문에 한자 없음, 답이 문장이 아님 (1505개, 392쪽).
     `exact` 를 빼면 ①과 ANLS 0.5 이상만 보는 느슨한 기준(1663개)이 되는데, 교사 답에 직함·수식어가 덧붙은 것까지 학습돼 쓰지 않음
   - ④ 두 번째 묶음 (질문 글자의 OCR 오타와 실행 때 입력의 차이를 줄이려고 추가):
     - 출제용 쪽: `python submission/train/teacher/pdf_pages.py data/train PDFPAGES` (정답 블록 + PDF 글자 레이어의 원문 글자, 표는 PyMuPDF 표 찾기 → GFM)
     - 풀이용 쪽 = 실행 때와 같은 예측 쪽 JSON: `python submission/train/train_agent.py prep --splits train --cv CV --work work/predtrain --fresh`
       → `python submission/train/teacher/pred_pages.py work/predtrain/train.jsonl PRED` (3단계의 교차 학습 DLA 라 train 쪽도 학습에 안 쓴 DLA 로 예측)
     - 출제: `python submission/train/teacher/qa_gen.py <Qwen3-4B> PDFPAGES q_{style}_{i}.jsonl --shard {i}/{n} --k {K} --style {style}`
       (general2 4조각 K=8, table 2조각 K=6, detail 4조각 K=6 — 어미 다양화, 표 행·열 조건, 헷갈리는 수치·인물 질문)
     - `python submission/train/teacher/qa_mix.py select PDFPAGES q_new.jsonl q_*.jsonl` (4057개)
     - 교사 풀이: `python submission/train/teacher/qa_teacher.py <Qwen3-4B> q_new.jsonl PRED ans_new` (메모리가 모자라 멈추면 `--resume`)
     - `python submission/train/teacher/qa_mix.py join PRED q_new.jsonl ans_new train_new.jsonl clean anls=0.8`
       → 출제 답과 ANLS 0.8 이상(원문 글자와 OCR 글자의 띄어쓰기 차이 허용), 답이 근거 블록 OCR 글자에 그대로 있음, 사람 질문에 직함·소속이 붙은 답 빼기 (2247개, 369쪽)
   → 두 묶음을 합친 학습 데이터(추가 생성 데이터)를 `train/data/qa_train.jsonl` 로 함께 제출 (3752개 = ③ 1505 + ④ 2247, 모두 train 쪽, val·test 쪽 없음).
     `answer` = 학습 정답(교사 ② 답), `gen_answer` = 교사 ① 출제 답, `evidence` = 근거 블록 id, `"pages": "pred"` = ④ 묶음(예측 쪽 JSON 으로 학습)
   - `python submission/train/train_qa.py prep --qa train/data/qa_train.jsonl --pages PAGES --pred_pages PRED --work work/qa`
     `python submission/train/train_agent.py train --work work/qa --epochs 2 --seed 1 --out work/qa_out` → `work/qa_out/ep2` 를 `weights/agent/qa/` 로 복사
     (P100 에서 약 3시간 반. 목표 = 교사 응답 그대로 = 출력 수준 증류)
   - ④ 를 더한 효과: 같은 seed 끼리 비교해 val QA 304문항(직접 만든 두 세트) 0.858→0.878, 0.848→0.874, 0.848→0.896.
     ③ 만으로 학습하면 seed 에 따라 0.848~0.864 로 흔들려서, 세 쌍으로 확인한 뒤 바꿈. 넣은 어댑터는 미리 정한 seed 1 학습.

학습 대화는 val 을 쓰지 않습니다. val 은 설정을 고르는 데에만 썼습니다. QA 학습 데이터도 train 문서로만 만들었습니다.
