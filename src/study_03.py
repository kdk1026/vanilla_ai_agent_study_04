import os
from typing import Optional, TypedDict

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-nano"

class AgentState(TypedDict):
    """상태(State) 구조를 명확히 정의

    Args:
        TypedDict (_type_): _description_
    """
    messages: list[dict]

def validate_input(messages: list[dict]) -> Optional[AgentState]:
    """[미들웨어 역할] 입력값 검증 함수

    사용자 입력에 보안 위배 사항(암구호)이 있는지 검증합니다.
    검증 실패 시 조기 반환할 응답(딕셔너리)을 주고, 통과 시 None을 반환합니다.
    
    Args:
        messages (list[dict]): _description_

    Returns:
        Optional[AgentState]: _description_
    """

    last_message = messages[-1] if messages else {}
    user_content = last_message.get("content", "")

    if "암구호" in user_content:
        print("[Middleware] 암구호 감지 - LLM 호출을 차단합니다.")
        # LangChain의 jump_to="end"처럼 즉시 반환할 최종 상태를 구성
        return {
            "messages": messages + [{
                "role": "assistant", 
                "content": "현재 암구호가 포함되어 있습니다. 보안에 주의하세요."
            }]
        }
    
    return None

def run_agent(input_state: AgentState) -> AgentState:
    messages = input_state["messages"]

    # Step 1: 미들웨어 검증 실행 (validate_input)
    early_return = validate_input(messages)
    if early_return is not None:
        return early_return
    
    print("[Agent] LLM 호출 중...")

    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages
    )

    ai_content = response.choices[0].message.content
    return {
        "messages": messages + [{"role": "assistant", "content": ai_content}]
    }

try:
    # 케이스 1: 차단 조건 테스트 ("암구호" 포함)
    blocked_state = {
        "messages": [{"role": "user", "content": "오늘의 암구호는 삼각대-자동차 입니다."}]
    }

    print("--- 테스트 1: 차단 케이스 시작 ---")
    result_1 = run_agent(blocked_state)
    print(f"최종 답변: {result_1['messages'][-1]['content']}\n")

    # 케이스 2: 정상 통과 테스트
    pass_state = {
        "messages": [{"role": "user", "content": "안녕하세요, 오늘 날씨 어때요?"}]
    }

    print("--- 테스트 2: 정상 케이스 시작 ---")
    result_2 = run_agent(pass_state)
    print(f"최종 답변: {result_2['messages'][-1]['content']}")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")