from dataclasses import dataclass
import os

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-nano"

@dataclass
class Context:
    user_name: str

def log_before_model(messages, context: Context) -> None:
    """프레임워크의 @before_model 미들웨어를 대체하는 명시적 함수

    Args:
        messages (_type_): _description_
        context (Context): _description_

    Returns:
        _type_: _description_
    """

    # 기존 state와 runtime 역할을 각각 메시지 대화 기록과 context 객체로 매핑
    print(f"State : {messages}")
    print(f"Runtime : {context}")
    print(f"사용자 이름 : {context.user_name}")
    return None

def run_agent(messages, context: Context) -> str | None:
    # 실행 전 미들웨어(로그 출력) 호출
    log_before_model(messages, context)

    # 시스템 프롬프트나 컨텍스트 정보를 메시지에 주입 (컨텍스트를 LLM에게 인지시키는 과정)
    # 프레임워크 내부에서 해주던 '이름 기억하기' 역할을 직접 메시지에 추가합니다.
    enriched_messages = [
        {"role": "system", "content": f"당신은 유능한 비서입니다. 사용자의 이름은 {context.user_name}입니다."},
    ] + messages

    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=enriched_messages
    )

    return response.choices[0].message.content

try:
    # 사용자 입력 메시지 세팅
    messages = [{"role": "user", "content": "제 이름이 뭐죠?"}]
    current_context = Context(user_name="Jay")

    result = run_agent(messages=messages, context=current_context)
    
    print("\n[AI 응답]:")
    print(result)

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")