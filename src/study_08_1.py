import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)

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

# 3. 단건 조회 및 출력
item = store.get(namespace, "memory_001")
print("저장된 메모리:", item.value)
print()

print(item)
print()

# 4. 검색
items = store.search(namespace)
print("검색 결과 (1개):", items)
print()

# 5. 두 번째 메모리 저장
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

# 6. 두 번째 메모리 확인
item = store.get(namespace, "memory_002")
print("저장된 메모리:", item.value)
print()

# 7. 전체 검색 (memory_001, memory_002 모두 출력)
items = store.search(namespace)
print("검색 결과 (2개):", items)
print()