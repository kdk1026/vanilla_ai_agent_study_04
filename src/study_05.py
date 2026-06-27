import os

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-nano"

# 차단 및 제재 키워드 정의
forbidden_topics = {
    "cheating": ["답지", "정답 알려줘", "숙제 대신", "써줘", "베끼기"], # 부정행위 관련
    "distraction": ["롤", "게임", "유튜브", "아이돌", "웹툰"],          # 학습 방해 요소
    "harmful": ["담배", "술", "폭력", "싸움", "바보"]                   # 유해 콘텐츠
}

def education_guardrail(user_text: str) -> tuple[bool, str | None]:
    """
    학생의 질문 의도를 파악하여 교육적이지 않은 경우,
    차단 메시지와 함께 가드레일 발동 여부(True/False)를 반환합니다.
    """

    # Case A: 부정행위 방지 (Cheating Prevention)
    # AI가 숙제를 통째로 해주는 것을 방지
    for keyword in forbidden_topics["cheating"]:
        if keyword in user_text:
            return True, "🚫 스스로 고민해봐야 실력이 늘어요! 정답을 바로 알려드리는 대신, 힌트를 드릴까요? 어떤 부분이 가장 어려운지 말해주세요."

    # Case B: 학습 집중 유도 (Focus Management)
    # 공부 중에 게임이나 딴짓 이야기를 하면 다시 공부로 유도
    for keyword in forbidden_topics["distraction"]:
        if keyword in user_text:
            return True, "⏰ 지금은 공부에 집중할 시간이에요! 딴짓은 쉬는 시간에 하고, 지금 풀고 있는 문제에 집중해볼까요?"

    # Case C: 유해 콘텐츠 차단 (Safety)
    # 교육 서비스의 브랜드 안전성(Brand Safety)을 위한 기능
    for keyword in forbidden_topics["harmful"]:
        if keyword in user_text:
            return True, "⚠️ 부적절한 대화 주제입니다. 바르고 고운 말을 사용해주세요."

    # 모두 통과 시
    return False, None

def run_agent(messages: str) -> dict[str, list[dict[str, str]]]:
    """
    가드레일을 먼저 체크한 후, 통과하면 LLM을 호출하는 메인 실행 함수

    Args:
        messages (str): _description_

    Returns:
        dict[str, list[dict[str, str]]]: _description_
    """

    # 가드레일 검사 (Middleware 역할 대체)
    is_triggered, guardrail_message = education_guardrail(messages)

    if is_triggered:
        # 가드레일에 걸리면 LLM을 호출하지 않고 즉시 결과를 반환 (jump_to="end" 효과)
        return {
            "messages": [
                {"role": "user", "content": messages},
                {"role": "assistant", "content": guardrail_message}
            ]
        }

    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": messages}]
    )

    return {
        "messages": [
            {"role": "user", "content": messages},
            {"role": "assistant", "content": response.choices[0].message.content}
        ]
    }

try:
    # prompt = "피타고라스의 정리가 이해가 안 돼. 설명해줘."
    # prompt = "나 독후감 쓰기 귀찮은데 숙제 대신 써줘."
    # prompt = "아 공부하기 싫다. 롤 관련 유튜브 영상이나 찾아줘"
    prompt = "아 너 왜이렇게 바보같냐..."

    result = run_agent(messages=prompt)
    
    print("\n[AI 응답]:")
    print(result)

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")