import os

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from openai.types.chat import ChatCompletion


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_IDS = ["gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4"]

def dynamic_model_selector(messages: list[dict]) -> ChatCompletion:
    """
    메시지 목록을 받아 마지막 메시지의 길이에 따라
    적절한 모델을 선택하고 OpenAI API를 호출하는 함수

    Args:
        messages (list[dict]): _description_

    Returns:
        ChatCompletion: _description_
    """

    # 최근 사용자 입력 메시지 추출
    # (일반적으로 대화 기록의 마지막 메시지 혹은 'user' 역할의 메시지)
    last_msg = ""
    if messages:
        # 가장 마지막 메시지의 content 추출
        last_msg = messages[-1].get("content", "")
    
    msg_len = len(last_msg)

    # 길이에 따라 모델 선택
    if msg_len < 10:
        model_name = MODEL_IDS[0]
    elif msg_len < 30:
        model_name = MODEL_IDS[1]
    else:
        model_name = MODEL_IDS[2]
    
    print(f"🔁 메시지 길이: {msg_len}, 선택된 모델: {model_name}")

    # 선택된 모델로 OpenAI API 호출
    response = client.chat.completions.create(
        model=model_name,
        messages=messages
    )

    return response

try:
    # prompt = "안녕하세요"
    # prompt = "안녕하세요. 저는 Jay입니다."
    prompt = "안녕하세요. 저는 Jay입니다. 인공지능에 관해 궁금한게 있어요."

    messages = [{"role": "user", "content": prompt}]

    result = dynamic_model_selector(messages)

    print("\n[AI 응답]:")
    print(result.choices[0].message.content)

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")