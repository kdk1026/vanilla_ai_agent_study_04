from dataclasses import dataclass, field, replace
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-nano"
PREMIUM_MODEL_ID = "gpt-5.4-mini"

# Context 및 프레임워크 흉내 내기용 데이터 클래스 정의
@dataclass
class Context:
    user_name: str
    is_premium: bool = False

@dataclass
class Runtime:
    context: Context

@dataclass
class ModelRequest:
    """ModelRequest 스펙을 그대로 dataclass로 구현

    Returns:
        _type_: _description_
    """

    model: str
    messages: List[Dict[str, str]]
    runtime: Optional[Runtime] = None
    state: Dict[str, Any] = field(default_factory=dict)

    # request.override() 메서드 확장 (이번엔 model을 바꿀 수 있도록 지원)
    def override(self, **kwargs):
        # 파이썬 내장 replace 함수를 써서 넘겨받은 인자(model 등)만 동적으로 변경
        return replace(self, **kwargs)

def dynamic_model_selector(request: ModelRequest, handler) -> Any:
    """모델 동적 선택 미들웨어 함수 구현

    Args:
        request (ModelRequest): _description_
        handler (_type_): _description_

    Returns:
        Any: _description_
    """

    # request.runtime.context에서 유저 정보 안전하게 추출
    user_name = request.runtime.context.user_name
    is_premium = request.runtime.context.is_premium

    # 프리미엄 여부에 따른 모델 스위칭 로직
    if is_premium:
        model_name = PREMIUM_MODEL_ID
        print(f'{user_name} 사용자는 프리미엄 회원입니다. {model_name}를 호출합니다.')
    else:
        model_name = MODEL_ID 
        print(f'{user_name} 사용자는 일반 회원입니다. {model_name}를 호출합니다.')
    
    # 프레임워크의 new_request = request.override(model=new_model) 부분을 흉내 냄
    # 순수 SDK에서는 모델명 문자열 자체를 오버라이드합니다.
    new_request = request.override(model=model_name)

    # 변경된 request를 다음 핸들러(진짜 API 호출부)로 토스!
    return handler(new_request)

def run_agent(messages: List[Dict[str, str]], context: Context):
    state = {"messages": messages.copy()}
    runtime = Runtime(context=context)

    # 초기 ModelRequest 객체 생성
    initial_request = ModelRequest(
        model=MODEL_ID,
        messages=messages,
        runtime=runtime,
        state=state
    )

    def openai_handler(req: ModelRequest):
        # OpenAI 공식 호출
        response = client.chat.completions.create(
            model=req.model, 
            messages=req.messages
        )
        return response.choices[0].message.content

    # @wrap_model_call 미들웨어 실행
    ai_response = dynamic_model_selector(initial_request, openai_handler)
    
    return ai_response

try:
    # 사용자 입력 메시지 세팅
    messages = [{"role": "user", "content": "안녕하세요"}]

    result_normal = run_agent(
        messages=messages, 
        context=Context(user_name="Jay", is_premium=False)
    )
    
    print("\n[AI 응답]:")
    print(f"{result_normal}\n")

    result_premium = run_agent(
        messages=messages,
        context=Context(user_name="Jay", is_premium=True)
    )
    
    print("\n[AI 응답]:")
    print(f"{result_premium}\n")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")