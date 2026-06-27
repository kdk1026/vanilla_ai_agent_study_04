from dataclasses import dataclass, field, replace
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-nano"

# Context 및 프레임워크 흉내 내기용 데이터 클래스 정의
@dataclass
class Context:
    user_name: str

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
    system_message: Optional[str] = None
    tool_choice: Any = None
    tools: List[Any] = field(default_factory=list)
    response_format: Any = None
    state: Dict[str, Any] = field(default_factory=dict)
    runtime: Optional[Runtime] = None
    model_settings: Dict[str, Any] = field(default_factory=dict)

    # request.override() 메서드 구현 (기존 객체를 복사하면서 특정 값만 변경)
    def override(self, system_prompt: str):
        return replace(self, system_message=system_prompt)
    
# 미들웨어 함수 구현
def inject_user_name(request: ModelRequest, handler) -> Any:
    print(f'Request : {request}')
    
    # request.runtime.context.user_name 접근법을 그대로 유지
    user_name = request.runtime.context.user_name if request.runtime else None
    
    if user_name:
        sys_prompt = f'사용자의 이름은 {user_name} 입니다.'
        # 구현해 둔 override 메서드 호출
        request = request.override(system_prompt=sys_prompt)
        
    return handler(request)

def log_after_model(state: Dict[str, Any]):
    # state["messages"][-1].content 형태를 유지하기 위해 객체 또는 딕셔너리 접근 구조 적용
    # 여기서는 딕셔너리 형태로 핸들링합니다.
    last_message = state["messages"][-1]
    # 프레임워크에 따라 객체(.content)일 수도, 딕셔너리(['content'])일 수도 있으므로 안전하게 처리
    content = last_message.content if hasattr(last_message, 'content') else last_message.get('content')
    print(f'모델 응답 완료 후 : {content}')
    return None

def run_agent(messages: List[Dict[str, str]], context: Context) -> Any:
    # 가상의 state와 runtime 구축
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
        # 대화 메시지 조립 (system_message가 override되었다면 최상단에 추가)
        final_messages = []
        if req.system_message:
            final_messages.append({"role": "system", "content": req.system_message})
        final_messages.extend(req.messages)

        # OpenAI 공식 호출
        response = client.chat.completions.create(
            model=req.model,
            messages=final_messages
        )
        return response.choices[0].message
    
    # @wrap_model_call 미들웨어 실행
    # 순수 파이썬이므로 함수를 직접 호출하고 handler를 인자로 넘깁니다.
    ai_message_obj = inject_user_name(initial_request, openai_handler)

    # 상태(state) 업데이트
    state["messages"].append(ai_message_obj)

    # @after_model 미들웨어 실행
    log_after_model(state)

    return ai_message_obj.content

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