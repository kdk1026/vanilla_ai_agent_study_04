# RunTime & State

- Advanced Agent 구현을 위한 사전 지식
    - Runtime : Agent 실행에 필요한 공유 정보
        - Context : 사용자 Id나 데이터베이스 연결 URL 처럼 Agent 실행 시 변하지 않는 정보 → 보안 및 권한 제어
        - Store : 사용자의 선호, 이름 등 장기 메모리 → 개인화 제어
        - Stream writer : Agent 내부 작동 로그 등 실시간 이벤트 출력 기능
    - State : Agent가 작동하며 만든 결과물 → 대화 흐름 제어
        - Message : Model이 Runtime을 참조해가며 만든 결과물
        - tool_results : Tool이 만든 정보 모음