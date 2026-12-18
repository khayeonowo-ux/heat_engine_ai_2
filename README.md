# 스털링 엔진 열효율 예측·개선 추천 AI

입력: 고온·저온 온도(또는 온도 차이), 부품 재료 6종, 작동 유체, 평균 봉입 압력, RPM
출력: AI 예측 열효율, 그렇게 나온 이유, 효율을 높이는 방안

## 배포 (GitHub + Streamlit Community Cloud)
1. GitHub 새 저장소 맨 위에 아래 파일을 모두 업로드
   app.py, model.py, advisor.py, physics.py, requirements.txt, README.md
2. share.streamlit.io 에서 Create app, Main file path는 app.py

## PC에서 실행
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

## 파일
- physics.py : 스털링 사이클 식, 손실 모델, 재료·기체 값, 가상 데이터
- model.py   : AI 학습 (카르노 효율 대비 비율을 학습)
- advisor.py : 이유 설명, 개선 방안 추천
- app.py     : 화면

## 핵심 식 (재생기가 불완전한 스털링 사이클)
    효율 = (TH-TC) / (TH + (1-열회수율) x (Cv/R) x (TH-TC) / ln(압축비))
열회수율 100%면 카르노 효율과 같다. 압축비는 1.5로 고정.

## 손실 크기 보정
NASA GPU-3 시험(https://www.osti.gov/biblio/6321358)
6.9 MPa, 1500 rpm, 가열기 677 ℃에서 헬륨 21.3%, 수소 26.4%에 두 상수를 맞췄다.
저온 288 K, 재료 구성은 가정이다.
`python physics.py`로 기준 조건의 값을 확인할 수 있다.

## 보고서에 꼭 적을 한계
- 측정값 2개에 맞춘 것은 '보정'이지 '검증'이 아니다.
- 재료 값, 손실 식, 부품 내열 한계는 직접 정한 가정값이다.
- AI의 오차와 R²는 가상 데이터에 대한 값이다.
- 출력(W), 비용, 압축비 변화는 다루지 않는다.
