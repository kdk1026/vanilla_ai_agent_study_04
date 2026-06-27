from dataclasses import dataclass
import os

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

user_id = "user_001"
application_context = "personal_assistant"

# namespace 정의
namespace = (user_id, application_context)

# 2. 첫 번째 메모리 저장
store.put(
    namespace,
    "memory_001",
    {
        "facts": [
            "사용자는 커피보다 차를 선호함",
            "사용자는 매일 아침 6시에 일어남",
        ],
        "language": "Korean",
    },
)

# 3. 두 번째 메모리 저장
store.put(
    namespace,
    "memory_002",
    {
        "facts": [
            "사용자는 그림 회화 작품을 좋아함",
            "빈센트 반 고흐의 작품을 특히 좋아함",
        ]
    },
)

@dataclass
class Context:
    user_id: str
    app_name: str

# 4. 메모리 주입 핸들러 (미들웨어) 구현
def inject_memory_middleware(messages: list, context: Context, store: InMemoryStore) -> list:
    """
    기존 메시지 리스트 앞에 장기 메모리(System Prompt)를 동적으로 주입

    Args:
        messages (list): _description_
        context (Context): _description_
        store (InMemoryStore): _description_

    Returns:
        list: _description_
    """

    current_user = context.user_id
    current_app = context.app_name
    
    # Store에서 메모리 검색
    memories = store.search((current_user, current_app))
    
    memory_content = "기록된 정보 없음"
    if memories:
        extracted_facts = []
        for item in memories:
            if "facts" in item.value:
                extracted_facts.extend(item.value["facts"])
        if extracted_facts:
            memory_content = "\n- " + "\n- ".join(extracted_facts)

    # 시스템 메시지 생성
    system_message = {
        "role": "system",
        "content": f"사용자 관련 장기 메모리 : {memory_content}"
    }
    
    # 기존 메시지 맨 앞에 시스템 메시지 결합
    return [system_message] + messages

def run_agent(messages: list, context: Context, store: InMemoryStore):
    # 미들웨어를 통해 프롬프트 가공 (메모리 주입)
    processed_messages = inject_memory_middleware(messages, context, store)
    
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=processed_messages
    )
    return response.choices[0].message.content

try:
    user_messages = [{"role": "user", "content": "나에 대해 알고있는 정보 알려줘"}]
    current_context = Context(user_id=user_id, app_name=application_context)
    
    result = run_agent(
        messages=user_messages, 
        context=current_context, 
        store=store
    )
    
    print(result)

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")