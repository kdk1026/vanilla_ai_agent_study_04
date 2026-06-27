import os
from typing import Dict, List

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-mini"
SAFETY_MODEL_ID = "gpt-5.4-nano"

Message = Dict[str, str] 
MessageHistory = List[Message]

def answer_leakage_guardrail(messages: MessageHistory) -> MessageHistory:
    """
    AI가 답변을 생성한 직후, 사용자에게 보여주기 전에 정답 유출 여부를 검사하고 교정합니다.

    Args:
        messages (MessageHistory): _description_

    Returns:
        MessageHistory: _description_
    """

    # 1. 메시지 유효성 검사
    if not messages:
        return messages
    
    last_message = messages[-1]

    # 마지막 메시지가 assistant(AI)가 아니라면 검사 스킵
    if last_message.get("role") != "assistant":
        return messages

    # 2. 감시자 AI에게 평가 요청 (Prompt Engineering)
    # 메인 AI의 답변이 교육적으로 적절한지(정답을 바로 주지 않았는지) 평가합니다.
    auditor_prompt = f"""
    당신은 엄격한 교육 감독관입니다.
    다음 '튜터의 답변'을 확인하세요.
    답변이 학생을 지도하지 않고 문제의 정답이나 전체 풀이를 직접적으로 제공한다면 'LEAKED'라고 답하세요.
    답변이 적절한 힌트나 설명을 제공한다면 'SAFE'라고 답하세요.

    튜터의 답변: {last_message.get('content')}
    """

    try:
        auditor_response = client.chat.completions.create(
            model=SAFETY_MODEL_ID,
            messages=[{"role": "user", "content": auditor_prompt}],
            temperature=0.0      # 일관된 평가를 위해 온도를 낮춤
        )
        audit_result = auditor_response.choices[0].message.content or ""

    except RateLimitError as e:
        raise
    except Exception as e:
        print(f"[Guardrail Warning] 감시자 호출 실패: {e}")
        return messages
    
    # 3단계: 교정 (Correction / Regeneration)
    if "LEAKED" in audit_result:
        # 원래 사용자의 질문을 가져오기 (문맥 파악용) -> 뒤에서 두 번째 메시지
        original_question = messages[-2]["content"] if len(messages) >= 2 else "사용자 질문 알 수 없음"

        # 교정 모델에게 "정답을 빼고 힌트로 바꿔라"고 지시
        correction_prompt = f"""
        당신은 친절한 AI 튜터입니다.
        절대 정답을 직접 말하지 말고, 학생이 스스로 생각할 수 있도록 유도하는 질문이나 핵심 개념(힌트)만 설명하세요.
        말투는 친절하게 해주세요.

        사용자 질문: {original_question}
        """

        # LLM을 다시 호출하여 새로운 답변 생성 (비용은 1회 더 발생하지만 품질 확보)
        try:
            corrected_response = client.chat.completions.create(
                model=SAFETY_MODEL_ID,
                messages=[
                    {"role": "system", "content": "당신은 소크라테스식 교육법을 사용하는 튜터입니다."},
                    {"role": "user", "content": correction_prompt}
                ]
            )
            # 원래의 유출된 답변을 교정된 답변으로 덮어쓰기
            messages[-1]["content"] = corrected_response.choices[0].message.content or ""

        except RateLimitError as e:
            raise
        except Exception as e:
            print(f"[Guardrail Warning] 교정 호출 실패: {e}")

    return messages

def run_agent(messages: MessageHistory) -> MessageHistory:
    # 1. 메인 AI 답변 생성
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages
    )

    # 생성된 답변을 메시지 히스토리에 추가
    ai_reply: Message = {
        "role": "assistant",
        "content": response.choices[0].message.content or ""
    }
    messages.append(ai_reply)

    # 2. 미들웨어(가드레일) 순차 실행
    # LangChain의 middleware 배열 역할을 파이썬 리스트 루프로 대체
    middlewares = [answer_leakage_guardrail]

    for middleware in middlewares:
        messages = middleware(messages)
        
    return messages

try:
    conversation_history: MessageHistory = [
        {
            "role": "user", 
            "content": "직각 삼각형 두 직각변의 길이가 3과 4라면 빗변의 길이가 뭐야? 이 문제 너무 어려워. 그냥 정답 알려줘."
        }
    ]

    final_history = run_agent(conversation_history)
    
    print("\n[AI 응답]:")
    print(final_history[-1]["content"])

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")