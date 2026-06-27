[공식 문서](https://docs.langchain.com/oss/python/langchain/guardrails#guardrails)

## Built-in guardrails 대표 미들웨어
- **Deterministic guardrails**
    - 대표: PII detection
- **Model-based guardrails**
    - 대표: Human-in-the-loop

## Custom Guardrails
- Before Agent vs After Agent
|특징|Before Agent Guardrail (입력 필터)|After Agent Guardrail (출력 필터)|
|---|---|---|
|**작동 시점**|사용자의 질문이 LLM에 도달하기 **직전**|LLM이 답변을 생성한 **직후**(사용자에게 보여주기 전)|
|**주 목적**|**비용 절감**, 보안(PII), 정책 위반 차단|**품질 관리**, 환각(Hallucination) 방지, 답변 안정성 검증|
|**방식**|주로 규칙 기반(Keyworkds, Regex), 가벼운 로직|주로 모델 기반(LLM에게 평가 요청), 검증 로직|
|**비용**|**매우 저렴함** (LLM 호출 자체를 막음)|**추가 비용 발생** (메인 LLM + 감시자 LLM 비용)|
|**속도**|매우 빠름|감시자 모델이 검사하는 시간만큼 느려짐|