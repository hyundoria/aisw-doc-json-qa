# Qwen 시스템 프롬프트 (선택)

`harness/agent.py` 가 읽는 시스템 프롬프트입니다(내부 구현을 바꾸면 쓰지 않아도 됩니다).

| 파일 | 쓰이는 곳 | 없으면 |
|---|---|---|
| `system.txt` | Task 1 시스템 프롬프트 | `harness/protocol.py` 의 `SYSTEM` |
| `qa_system.txt` | Task 2 시스템 프롬프트 | `harness/qa_protocol.py` 의 `QA_SYSTEM` |

- 파일 전체(UTF-8 텍스트)가 그대로 system 메시지가 됩니다. 쪽마다 바뀌는 내용은 넣을 수 없습니다.
- 어댑터를 학습할 때 쓴 프롬프트와 같게 맞추세요.
