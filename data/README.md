# 데이터 준비

demo.json은 합성 예제다. 실제 평가에는 별도로 확보한 원본 학습 CSV가 필요하다. 개인용 파일은 이 폴더 아래 private/에 둔다. 원본과 가공본의 재배포 가능 여부는 확인되지 않았다.

| 필드 | 용도 |
|---|---|
| site_token | 사이트 단위 학습·검증 분리 |
| task, history | 과제와 이전 행동 문자열 |
| candidate_elements | candidate_id, tag, text, attrs를 가진 객체 배열의 JSON 문자열 |
| target_id | 정답 후보 ID. 행 안에서 유일해야 함 |
| op | CLICK, TYPE, SELECT별 진단 |
| value | 입력 또는 선택 값. 순위 평가에서는 미사용 |

UTF-8 CSV 첫 행에 필드명이 필요하다. cleaned_html과 id는 경량 모델에서 사용하지 않는다. 테스트 파일에는 정답이 없어 이 평가에 사용할 수 없다.
