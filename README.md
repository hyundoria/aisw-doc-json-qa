# 공문서 한 쪽을 JSON으로 — AISW 텀프로젝트

공문서 쪽 이미지 한 장을 블록·라벨·읽기 순서·글자가 담긴 JSON(ISOFT DLA v1.0)으로 바꾸고(Task 1),
그 JSON을 근거로 질문에 답하는(Task 2) 시스템입니다. 실행 모델은 모두 작은 공개 모델이고,
최종 출력은 규정에 따라 Qwen3-0.6B가 직접 씁니다.

- 발표 자료: [`presentation/`](presentation/)
- 코드: [`submission/`](submission/) (최종 제출본에서 직접 작성한 부분)

## 구조

```
Task 1  쪽 이미지 id → Qwen3-0.6B + LoRA ⇄ 도구 ① detect_layout (YOLO11n)
                                          ② run_ocr (EasyOCR: CRAFT + 미세조정 인식기)
                    → ③ Qwen이 최종 JSON 작성
Task 2  Task 1 쪽 JSON + 질문 → Qwen3-0.6B + QA LoRA (Qwen3-4B 교사로 증류) → {"answer", "evidence"}
```

| 구성 | 시작 모델 | 한 일 |
|---|---|---|
| DLA | YOLO11n (COCO) | 문서 라벨 7종으로 미세조정, 입력 1280, 좌우 뒤집기·모자이크 끔 |
| OCR 인식기 | EasyOCR korean_g2 | PDF 글자 레이어로 만든 글줄 33,180개로 이어 학습, 문자 370자 추가 |
| OCR 검출 보완 | CRAFT (학습 안 함) | 줄 앞 기호(□ ▲ ➊ 등)까지 글줄 상자를 넓힘 (`engines/ocr.py` `extend_boxes`) |
| Task 1 Qwen | Qwen3-0.6B | 실행 때와 같은 도구 대화 1,239개로 LoRA: 도구 호출 순서·도구 글자 그대로 옮기기·JSON 형식 |
| Task 2 Qwen | Qwen3-0.6B | Qwen3-4B가 출제 → 같은 4B가 제출 프롬프트로 다시 풀기 → 답이 일치한 3,752문항으로 LoRA (출력 수준 증류) |

## 결과 (val)

| Task 1 · 키트 자가 점검, val 56쪽 | 최종 |
|---|---|
| 박스 F1 | 0.966 |
| 라벨 F1 | 0.919 |
| 글자 근거 일치 (Qwen 글자 = OCR 도구 글자) | 0.994 |
| 형식 통과 | 56 / 56 |

| Task 2 · 공식 계산식, val 쪽으로 직접 만든 143문항 | 기반 0.6B | 최종 |
|---|---|---|
| qa_score | 0.426 | 0.885 |
| ANLS | 0.591 | 0.888 |
| 정확 일치 | 0.524 | 0.867 |
| 근거 블록 맞음 | 0.503 | 0.965 |

교사 Qwen3-4B가 같은 문항에서 0.904이고, 공식 test 질문은 공개되지 않아 val 질문을 직접 만들어 쟀습니다.

남은 한계:
- 1280 입력에서 쪽 높이 75%를 넘는 큰 표의 아래가 잘립니다(YOLO 회귀 상한 960px). 1024로 다시 검출하는 보정은 후처리 금지 규정으로 뺐습니다.
- Qwen은 DLA 라벨을 고치지 못하고 그대로 옮깁니다.
- QA에서 표의 옆 행·칸 값을 고르는 오류가 남아 있습니다.

## 이 레포에 있는 것과 없는 것

| 포함 | 제외 |
|---|---|
| `engines/` DLA·OCR·도구 구현 | 과제 키트의 `harness/` (실행기·프로토콜·채점, 과제 배포물) |
| `train/` 모든 학습 코드 (DLA, OCR, Task 1·2 LoRA, 교사 데이터 생성) | 학습 가중치 (`weights/`) |
| `prompts/qa_system.txt` QA 프롬프트, `agent_config.json` 생성 설정 | 데이터와 직접 만든 학습·평가 데이터 |

실행·재학습에는 과제 키트(harness, data)가 필요합니다. 키트의 `submission/` 자리에 이 폴더를 두고,
가중치를 학습해 `submission/weights/`에 넣으면 됩니다. 제출 가중치를 만든 명령과 설정은
[`submission/train/README.md`](submission/train/README.md)에 순서대로 적어 두었습니다.

키트 `harness/agent.py`에서 바꾼 점 (규정이 허용하는 범위):
- Task 2는 `weights/agent/qa/` 어댑터를 따로 씀
- 형식이 깨진 응답은 같은 Qwen으로 다시 생성 (최대 5번), QA는 답이 근거 블록 글자에 그대로 있어야 통과
