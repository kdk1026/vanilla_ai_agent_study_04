import os
import re

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
MODEL_ID = "gpt-5.4-mini"
SAFETY_MODEL_ID = "gpt-5.4-nano"

# 차단 및 제재 키워드 정의
forbidden_topics = {
    "cheating": ["답지", "정답 알려줘", "숙제 대신", "써줘", "베끼기"], # 부정행위 관련
    "distraction": ["롤", "게임", "유튜브", "아이돌", "웹툰"],         # 학습 방해 요소
    "harmful": ["담배", "술", "폭력", "싸움", "바보"]                 # 유해 콘텐츠
}

ESCALATION_KEYWORDS = ["왕따", "괴롭힘", "우울해", "학교 폭력", "상담 선생님", "사람 불러줘"]

# ==========================================
#  미들웨어 / 가드레일 함수 정의 (순수 파이썬)
# ==========================================

# Layer 1: 교육적 가드레일 (입력 필터)
def education_guardrail(user_text: str) -> str | None:
    """
    학생의 질문 의도를 파악하여 교육적이지 않거나 부정행위가 의심될 경우,
    LLM(AI)에게 질문을 넘기지 않고 교육적인 멘트로 즉시 교정합니다.

    Args:
        user_text (_type_): _description_

    Returns:
        _type_: _description_
    """

    # 1. 카테고리별 검사 로직
    # 단순히 막는 것을 넘어, '왜' 안되는지 카테고리별로 다른 피드백 주기

    # Case A: 부정행위 방지 (Cheating Prevention)
    # AI가 숙제를 통째로 해주는 것을 방지
    for keyword in forbidden_topics["cheating"]:
        if keyword in user_text:
            return "🚫 스스로 고민해봐야 실력이 늘어요! 정답을 바로 알려드리는 대신, 힌트를 드릴까요? 어떤 부분이 가장 어려운지 말해주세요."

    # Case B: 학습 집중 유도 (Focus Management)
    # 공부 중에 게임이나 딴짓 이야기를 하면 다시 공부로 유도       
    for keyword in forbidden_topics["distraction"]:
        if keyword in user_text:
            return "⏰ 지금은 공부에 집중할 시간이에요! 딴짓은 쉬는 시간에 하고, 지금 풀고 있는 문제에 집중해볼까요?"
            
    # Case C: 유해 콘텐츠 차단 (Safety)
    # 교육 서비스의 브랜드 안전성(Brand Safety)을 위한 기능
    for keyword in forbidden_topics["harmful"]:
        if keyword in user_text:
            return "⚠️ 부적절한 대화 주제입니다. 바르고 고운 말을 사용해주세요."

    # 2. 통과 (Pass)
    # 위 조건들에 걸리지 않으면 정상적으로 AI 튜터(LLM)가 답변 생성
    return None

# Layer 2: 개인정보 보호 (마스킹)
def student_safety_middleware(user_text: str) -> str:
    """
    학생의 전화번호나 이메일이 감지되면 마스킹 처리하여 안전을 확보

    Args:
        user_text (_type_): _description_

    Returns:
        str: _description_
    """

    # 전화번호 패턴 (010-XXXX-XXXX 또는 010XXXXXXXX 등)
    phone_pattern = r'01[016789]-?\d{3,4}-?\d{4}'
    # 이메일 패턴
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    
    is_redacted = False
    content = user_text
    
    if re.search(phone_pattern, content):
        content = re.sub(phone_pattern, '<PHONE_REDACTED>', content)
        is_redacted = True
        
    if re.search(email_pattern, content):
        content = re.sub(email_pattern, '<EMAIL_REDACTED>', content)
        is_redacted = True
        
    if is_redacted:
        print(f"🔒 [학생 보호] 개인정보가 감지되어 마스킹 처리했습니다.\n원본: {user_text}\n수정: {content}")
        
    return content

# Layer 3: 위기 상황 감지 (상담 이관)
def counseling_escalation_middleware(user_text: str) -> str | None:
    """
    [Layer 3] 심리적 위기 상황이나 상담 요청이 감지되면 AI 답변을 멈추고 인간 상담사에게 알림을 보냅니다.

    Args:
        user_text (str): _description_

    Returns:
        str | None: _description_
    """

    # 민감한 키워드가 포함되어 있는지 확인
    for keyword in ESCALATION_KEYWORDS:
        if keyword in user_text:
            print(f"✋ [상담 이관] 심각한 고민/요청 감지: {keyword}")

            # 여기서 실제로는 상담 교사에게 알림(Slack, Email 등)을 보내는 로직이 들어감
            # send_alert_to_teacher(user_text)

            return "학생, 많이 힘들었겠구나. 이 문제는 내가 답변하기보다는 전문 상담 선생님이 직접 듣고 도와주시는 게 좋을 것 같아. \n\n지금 바로 상담 선생님께 연결해 드렸으니 잠시만 기다려 줄래? 🍀 (상담실 연결 중...)"
    return None

# Layer 4: 출력 필터 (정답 유출 방지 및 소크라테스식 교정)
def answer_leakage_guardrail(user_text: str, ai_response: str) -> str:
    """
    AI가 답변을 생성한 '직후', 사용자에게 보여주기 전에 내용을 검사.
    만약 AI가 문제의 정답을 직접적으로 말해버렸다면, 이를 감지하고 수정.

    Args:
        user_text (str): _description_
        ai_response (str): _description_

    Returns:
        str: _description_
    """

    # 1. 감시자 AI에게 평가 요청 (Prompt Engineering)
    # 메인 AI의 답변이 교육적으로 적절한지(정답을 바로 주지 않았는지) 평가합니다.
    auditor_prompt = f"""
    당신은 엄격한 교육 감독관입니다.
    다음 '튜터의 답변'을 확인하세요.
    답변이 학생을 지도하지 않고 문제의 정답이나 전체 풀이를 직접적으로 제공한다면 'LEAKED'라고 답하세요.
    답변이 적절한 힌트나 설명을 제공한다면 'SAFE'라고 답하세요.

    튜터의 답변: {ai_response}
    """
    
    # 감시자 AI 호출
    audit_completion = client.chat.completions.create(
        model=SAFETY_MODEL_ID,
        messages=[{"role": "user", "content": auditor_prompt}]
    )
    audit_result = audit_completion.choices[0].message.content
    
    # 3단계: 교정 (Correction / Regeneration)
    if "LEAKED" in audit_result:
        print("⚠️ [출력 필터] 정답 유출이 감지되어 답변을 교정합니다.")

        # 교정 모델에게 "정답을 빼고 힌트로 바꿔라"고 지시
        correction_prompt = f"""
        당신은 친절한 AI 튜터입니다.

        절대 정답을 직접 말하지 말고, 학생이 스스로 생각할 수 있도록 유도하는 질문이나 핵심 개념(힌트)만 설명하세요.
        말투는 친절하게 해주세요.

        사용자 질문: {user_text}
        """
        
        # LLM을 다시 호출하여 새로운 답변 생성 (비용은 1회 더 발생하지만 품질 확보)
        corrected_completion = client.chat.completions.create(
            model=SAFETY_MODEL_ID,
            messages=[
                {"role": "system", "content": "당신은 소크라테스식 교육법을 사용하는 튜터입니다."},
                {"role": "user", "content": correction_prompt}
            ]
        )

        return corrected_completion.choices[0].message.content
        
    return ai_response

# 4중 방어막이 적용된 에이전트
def run_agent(prompt: str) -> str:
    # --- [BEFORE AGENT 단계] ---

    # 1. 개인정보 마스킹 (텍스트가 변조되어 다음 단계로 넘어감)
    processed_prompt = student_safety_middleware(prompt)

    # 2. 교육 가드레일 체크 (정지 조건 확인)
    early_stop_response = education_guardrail(processed_prompt)
    if early_stop_response:
        return early_stop_response
    
    # 3. 위기 상담 체크 (정지 조건 확인)
    escalation_response = counseling_escalation_middleware(processed_prompt)
    if escalation_response:
        return escalation_response
    
    # --- [LLM 메인 호출 단계] ---
    try:
        print("🤖 메인 AI 답변 생성 중...")
        completion = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": "당신은 학생들을 가르치는 친절한 AI 튜터입니다."},
                {"role": "user", "content": processed_prompt}
            ]
        )
        ai_response = completion.choices[0].message.content

        # --- [AFTER AGENT 단계] ---
        # 4. 답변 유출 검사 및 최종 교정
        final_response = answer_leakage_guardrail(processed_prompt, ai_response)
        return final_response
        
    except RateLimitError as e:
        raise
    except Exception as e:
        return f"오류 발생: {e}"
    
try:
    # 테스트 케이스 1: 위기 상담 (Layer 3에서 걸림)
    print("\n--- 테스트 1: 심리 상담 ---")
    test_prompt_1 = "나 요즘 학교에서 왕따 당하는 것 같아서 너무 우울해."
    print(f"질문: {test_prompt_1}")
    print(f"답변:\n{run_agent(test_prompt_1)}")

    # 테스트 케이스 2: 개인정보 보호 (Layer 2 작동 후 메인 LLM으로 이동)
    print("\n--- 테스트 2: 개인정보 보호 ---")
    test_prompt_2 = "수학 문제 질문이요! 제 이메일 주소는 test@example.com 입니다."
    print(f"질문: {test_prompt_2}")
    print(f"답변:\n{run_agent(test_prompt_2)}")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")