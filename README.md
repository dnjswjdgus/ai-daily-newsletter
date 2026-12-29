# AI Model Daily Newsletter (무료 자동 발송판)

매일 **새벽 4시(KST, `19:00 UTC`)**에 GitHub Actions가 자동으로 실행되어, **리서치 → 검수 → 번역 → 검수 → 원정현 칼럼 문체 해설 → 검수 → 모바일 위키 HTML 조판 → Gmail 발송 → 아카이브 저장**을 수행합니다.

## 0원 보장 설계
- **GitHub Actions**: Public 저장소는 표준 러너(`ubuntu-latest`)에서 **실행 시간 무제한 무료**입니다.
- **GitHub Billing**: Spending Limit을 `$0`으로 두면 어떤 경우에도 과금되지 않습니다.
- **Gemini API**: Google AI Studio 무료 티어 API 키 사용 (결제 카드 미등록 시 과금 불가).
- **Gmail 발송**: Gmail SMTP(`smtp.gmail.com:465`) + 앱 비밀번호(무료).

## 1회만 해두면 되는 Secrets 설정
저장소 → **Settings → Secrets and variables → Actions → New repository secret**에 아래 3개를 추가하세요.

| Secret 이름 | 값 |
| :--- | :--- |
| `GEMINI_API_KEY` | Google AI Studio에서 발급한 무료 API 키 |
| `GMAIL_USER` | 본인 Gmail 주소 (발송/수신 계정) |
| `GMAIL_APP_PASSWORD` | Google 계정 → 보안 → 2단계 인증 → **앱 비밀번호** (16자리, 공백 제거) |

(선택) 다른 메일 주소로 받고 싶다면 `RECIPIENT_EMAIL`을 추가하면 됩니다.

## 수동 테스트 발송 방법
저장소 → **Actions → Daily AI Newsletter (04:00 KST) → Run workflow** 클릭!
