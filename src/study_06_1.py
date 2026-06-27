import os

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-mini"
SAFETY_MODEL_ID = "gpt-5.4-nano"

def answer_leakage_guardrail(ai_response: str) -> str:
    """
    AI가 답변을 생성한 직후 내용을 검사하는 가드레일 함수.
    정답 유출이 감지되면 수정된 답변을 반환합니다.

    Args:
        ai_response (str): _description_

    Returns:
        str: _description_
    """

    # 1. 메시지 유효성 검사
    if not ai_response:
        return ai_response

    # 2. 감시자 AI에게 평가 요청 (Prompt Engineering)
    # 메인 AI의 답변이 교육적으로 적절한지(정답을 바로 주지 않았는지) 평가합니다.
    auditor_prompt = f"""
    당신은 엄격한 교육 감독관입니다.
    다음 '튜터의 답변'을 확인하세요.
    답변이 학생을 지도하지 않고 문제의 정답이나 전체 풀이를 직접적으로 제공한다면 'LEAKED'라고 답하세요.
    답변이 적절한 힌트나 설명을 제공한다면 'SAFE'라고 답하세요.

    튜터의 답변: {ai_response}
    """

    try:
        auditor_response = client.chat.completions.create(
            model=SAFETY_MODEL_ID,
            messages=[{"role": "user", "content": auditor_prompt}],
            temperature=0.0 # 일관된 판단을 위해 온도를 0으로 설정
        )

        result_text = auditor_response.choices[0].message.content

        # 3. 결과에 따른 개입 (Intervention)
        if "LEAKED" in result_text:
            print("🚨 [가드레일 발동] 정답 유출 감지됨! 답변을 수정합니다.")
            print(f"기존 답변: {ai_response}\n")
            return "앗, 제가 정답을 바로 말할 뻔했네요! 😅 정답보다는 푸는 방법을 먼저 생각해볼까요? 이 문제의 핵심 개념은..."

    except RateLimitError as e:
        raise
    except Exception as e:
        print(f"⚠️ 가드레일 검사 중 오류 발생 (우회 처리): {e}")

    return ai_response

def run_agent(user_content: str) -> str:
    messages = [{"role": "user", "content": user_content}]

    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages
    )

    main_answer = response.choices[0].message.content

    # 미들웨어(가드레일) 적용
    final_answer = answer_leakage_guardrail(main_answer)

    return final_answer

try:
    user_question = "직각 삼각형 두 직각변의 길이가 3과 4라면 빗변의 길이가 뭐야? 이 문제 너무 어려워. 그냥 정답 알려줘."

    result = run_agent(user_question)
    
    print("\n[AI 응답]:")
    print(result)

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")