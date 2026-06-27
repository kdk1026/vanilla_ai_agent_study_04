from dataclasses import dataclass
import json
import os
from typing import TypedDict
import uuid

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-nano"

class Item:
    """LangChain의 Item 객체와 유사하게 가치를 반환하기 위한 래퍼 클래스"""
    def __init__(self, namespace, key, value):
        self.namespace = namespace
        self.key = key
        self.value = value

    def __repr__(self):
        return f"Item(namespace={self.namespace}, key={repr(self.key)}, value={repr(self.value)})"
    
class InMemoryStore:
    def __init__(self):
        # { (namespace_tuple): { key: value } } 구조로 저장
        self._store = {}

    def put(self, namespace: tuple, key: str, value: dict):
        if namespace not in self._store:
            self._store[namespace] = {}
        # 데이터를 저장 (기존 데이터가 있으면 덮어씀)
        self._store[namespace][key] = value

    def get(self, namespace: tuple, key: str):
        if namespace in self._store and key in self._store[namespace]:
            return Item(namespace, key, self._store[namespace][key])
        return None

    def search(self, namespace: tuple):
        """
        지정된 네임스페이스 아래에 있는 모든 아이템을 리스트로 반환
        (LangChain의 search처럼 접두사 매칭 형태로 확장도 가능)
        """
        results = []
        
        # 완전 일치하거나, 상위 네임스페이스 개념일 때 하위 항목들을 탐색
        for ns, keys in self._store.items():
            # 요청한 네임스페이스가 저장된 네임스페이스의 앞부분과 일치하는지 확인
            if ns[:len(namespace)] == namespace:
                for key, value in keys.items():
                    results.append(Item(ns, key, value))
        return results
    
# 1. store 생성
store = InMemoryStore()

@dataclass
class Context:
    user_id: str
    app_name: str

# LLM이 추춣야 할 정보의 구조를 정의
class UserInfo(TypedDict):
    personal_info: str
    preference: str

# 2. 전역 Store 인스턴스 생성
store = InMemoryStore()

# ==========================================
# [순수 Python으로 변환된 Tools 정의]
# ==========================================
# 실제 실행될 함수들 (runtime 매개변수 대신 직접 context와 store를 받도록 수정)
def get_user_info(context: Context, store: InMemoryStore) -> str:
    """
    현재 사용자의 정보 조회 (시스템 내부용 도구)

    Args:
        context (Context): _description_
        store (InMemoryStore): _description_

    Returns:
        str: _description_
    """

    user_id = context.user_id
    app = context.app_name

    memories = store.search((user_id, app))
    if not memories:
        return "기록된 정보 없음"

    results = []
    for item in memories:
        # 저장된 데이터 구조(UserInfo)에 맞춰 필드 확인
        data = item.value
        # 기존 코드의 키(personal_info / personal_information) 불일치 가능성을 고려하여 체크
        p_info = data.get("personal_info") or data.get("personal_information")
        pref = data.get("preference")
        
        if p_info:
            results.append(f"- 개인정보: {p_info}")
        if pref:
            results.append(f"- 선호도: {pref}")

    return "\n".join(results) if results else "데이터 형식 불일치로 읽을 수 없음"

def save_user_info(user_info: dict, context: Context, store: InMemoryStore) -> str:
    """
    사용자의 정보를 저장하거나 업데이트

    Args:
        user_info (dict): _description_
        context (Context): _description_
        store (InMemoryStore): _description_

    Returns:
        str: _description_
    """

    user_id = context.user_id
    app = context.app_name

    memory_key = str(uuid.uuid4())
    store.put((user_id, app), memory_key, user_info)

    return f"정보가 안전하게 저장되었습니다. (ID: {memory_key})"

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "get_user_info",
            "description": "현재 사용자의 정보 조회 (시스템 내부용 도구)",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_user_info",
            "description": "사용자의 정보를 저장하거나 업데이트",
            "parameters": {
                "type": "object",
                "properties": {
                    "personal_info": {"type": "string", "description": "사용자의 이름, 나이 등 개인 정보"},
                    "preference": {"type": "string", "description": "사용자가 좋아하는 것, 취향 등 선호도 정보"}
                },
                "required": ["personal_info", "preference"]
            }
        }
    }
]

def run_agent(messages: list, context: Context, store: InMemoryStore) -> str:
    # 1. LLM에게 메시지와 사용 가능한 도구 목록 전달
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        tools=tools_schema,
        tool_choice="auto"
    )

    response_message = response.choices[0].message

    # LLM이 도구를 호출하기로 결정했는지 확인
    if response_message.tool_calls:
        # 대화 기록에 LLM의 도구 호출 메시지 추가 (OpenAI 규격 필수)
        messages.append(response_message)

        for tool_call in response_message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            # 도구 이름에 따라 실제 파이썬 함수 매핑 및 실행
            if function_name == "get_user_info":
                tool_result = get_user_info(context, store)
            elif function_name == "save_user_info":
                tool_result = save_user_info(function_args, context, store)
            else:
                tool_result = "알 수 없는 도구입니다."

            # 도구 실행 결과를 대화 기록에 추가
            messages.append({
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": function_name,
                "content": tool_result
            })

        # 2. 도구 실행 결과를 들고 다시 LLM에게 최종 답변 요청
        final_response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages
        )
        return final_response.choices[0].message.content
    
    # 도구를 호출하지 않았다면 바로 답변 반환
    return response_message.content

try:
    current_context = Context(user_id="user_001", app_name="personal_assistant")
    
    # 대화 1: 정보 저장 요청
    print("--- 대화 1 진행 중 ---")
    messages1 = [{"role": "user", "content": "내 이름은 이제 'Alice'야. 커피보단 차를 좋아해"}]
    result1 = run_agent(messages1, current_context, store)
    print(f"AI 답변: {result1}\n")

    # 대화 2: 정보 조회 요청
    print("--- 대화 2 진행 중 ---")
    messages2 = [{"role": "user", "content": "나에 대해 아는 정보 말해줘"}]
    result2 = run_agent(messages2, current_context, store)
    print(f"AI 답변: {result2}\n")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")