from dataclasses import dataclass
import os
import re

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-nano"

@dataclass
class Context:
    user_name: str

########################
# 미들웨어 함수 정의
########################

def inject_user_name(request_messages, handler_func, context: Context):
    """[@wrap_model_call 대체] 실제 API 호출(handler)을 감싸서 전처리/후처리를 하는 함수

    Args:
        request_messages (_type_): _description_
        handler_func (_type_): _description_
        context (Context): _description_

    Returns:
        _type_: _description_
    """

    # 시스템 프롬프트에 유저 이름을 주입하여 request 구성
    enriched_request = [
        {"role": "system", "content": f"사용자의 이름은 {context.user_name}입니다."}
    ] + request_messages
    
    print(f'Request : {enriched_request}')
    
    # 실제 OpenAI API 호출 수행 (handler 호출)
    response_content = handler_func(enriched_request)
    return response_content

def log_after_model_hook(final_messages):
    """[@after_model 대체] 모델 응답 완료 후 호출될 훅(Hook) 함수

    Args:
        final_messages (_type_): _description_
    """

    # 대화 기록의 가장 마지막(최신) 메시지 출력
    print(f'모델 응답 완료 후 : {final_messages[-1]["content"]}')

def run_agent(messages, context: Context) -> str | None:
    def openai_handler(final_request_messages):
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=final_request_messages
        )
        return response.choices[0].message.content
    
    # 모델 호출 감싸기 (@wrap_model_call 실행)
    # openai_handler를 인자로 넘겨 미들웨어 내부에서 실행되도록 합니다.

    ai_response_text = inject_user_name(
        request_messages=messages, 
        handler_func=openai_handler, 
        context=context
    )

    # 상태 업데이트 (기존 메시지에 AI 응답 추가)
    updated_messages = messages + [{"role": "assistant", "content": ai_response_text}]

    # 모델 호출 완료 후 훅 실행 (@after_model 실행)
    log_after_model_hook(updated_messages)

    return ai_response_text

try:
    # 사용자 입력 메시지 세팅
    messages = [{"role": "user", "content": "제 이름이 뭐죠?"}]
    current_context = Context(user_name="Jay Pak")

    result = run_agent(messages=messages, context=current_context)
    
    print("\n[AI 응답]:")
    print(result)

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")