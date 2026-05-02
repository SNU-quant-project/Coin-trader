"""
HMM_strategy 패키지의 모든 튜닝 가능 변수 모음 (중앙 설정 파일).

────────────────────────────────────────────────────────────────────
사용 원칙 (반드시 지킬 것)
────────────────────────────────────────────────────────────────────
1. 이 파일은 "기본값 모음집" 역할만 한다.
   → 함수는 이 파일의 변수를 인자의 기본값으로만 사용한다.

2. 함수 내부에서 직접 config를 import 하지 말 것.
   → 단위 테스트 시 인자로 다른 값을 주입할 수 없게 됨.
   → 같은 함수를 여러 파라미터로 부를 수 없게 됨.

3. 호출하는 쪽 (verify_features.py, strategy.py 등)에서 config 값을
   인자로 명시적으로 전달한다.

────────────────────────────────────────────────────────────────────
좋은 예시 (Pattern B)
────────────────────────────────────────────────────────────────────
  # config.py
  ADX_PERIOD = 12

  # indicators.py
  def compute_adx(df, period=12):     # 인자로 받음
      ...

  # 호출하는 쪽
  from strategy.HMM_strategy import config
  adx = compute_adx(df, period=config.ADX_PERIOD)

────────────────────────────────────────────────────────────────────
나쁜 예시 (Pattern A — 절대 금지)
────────────────────────────────────────────────────────────────────
  # indicators.py
  from .config import ADX_PERIOD     # ← 함수 내부에서 직접 import
  def compute_adx(df):
      period = ADX_PERIOD            # ← 숨은 의존성
      ...
"""

# ─── 데이터 / 리샘플링 ────────────────────────────────────────────
DATA_PATH = "data/historical/BTC_USDT_1m.csv"
TIMEFRAME = "4h"        # pandas 리샘플링 문법: '1h', '4h', '1D' 등
                        # 소문자 'h' 사용 (pandas 2.x 표준; 'H'는 deprecated)
                        # 변경 시 ADX_PERIOD, R2_PERIOD, WINDOW_SIZE도
                        # 함께 검토 권장 (지표 기간이 시간 척도에 의존하므로)


# ─── 윈도우 ──────────────────────────────────────────────────────
WINDOW_SIZE  = 60       # 윈도우 내 봉 수 (4H 기준 60봉 = 10일)
PREDICT_SIZE = 60       # 예측 대상 윈도우 크기 (Phase 2~3에서 사용)
STEP_SIZE    = 1        # 롤링 스텝 (1 = 1봉씩 이동)


# ─── ADX ────────────────────────────────────────────────────────
ADX_PERIOD    = 12      # ADX 계산 기간 (donchian_adx_r2_B.py 기준값)
ADX_THRESHOLD = 25      # 추세/횡보 경계값 (Phase 3 분류기에서 사용)


# ─── R² ─────────────────────────────────────────────────────────
R2_PERIOD     = 40      # 선형회귀 기간 (donchian_adx_r2_B.py 기준값)
R2_THRESHOLD  = 0.55    # R² 임계값 (Phase 3 분류기에서 사용)


# ─── HMM (Phase 2에서 활성) ─────────────────────────────────────
N_STATES           = 3        # 국면 수 (Bull / Side / Bear)
HMM_N_ITER         = 200      # Baum-Welch 최대 반복 횟수
HMM_RANDOM_RESTART = 30       # Random Restart 횟수
HMM_COVARIANCE_TYPE = 'diag'  # 'spherical' | 'diag' | 'full'
                              # 현재 'diag' 사용 — 피처 간 독립 가정.
                              # 상관 높은 피처는 HMM_FEATURE_COLS에서 제외 권장.
                              # 나중에 'full'로 전환 가능: 전체 공분산 학습 →
                              # 상관성 자체를 모델이 처리, 더 많은 피처 활용 가능.
                              # (단 데이터가 충분하고 |r| < 0.9일 때만 'full' 안전)


# ─── 피처 분리 (HMM vs Meta Model) ──────────────────────────────
# HMM과 Meta Model에 서로 다른 피처 부분집합을 입력하고 싶을 때 사용.
# None이면 compute_window_features의 9개 피처를 모두 사용.
#
# 결정 기준:
#   - HMM: 국면을 직접 정의하는 피처만. 상관 높은 피처는 한쪽만.
#          covariance_type='diag'와 짝을 맞춰 신중히 선정.
#   - Meta: HMM 확률 + 보조/노이즈 필터 피처까지 포함 가능.
#
# 추가/제외 방법:
#   1. 아래 리스트에 피처명을 더하거나 빼기만 하면 됨
#   2. 가능한 피처명은 strategy/HMM_strategy/features/window_features.py의
#      FEATURE_COLUMNS 참조 (현재 9개)
#   3. 모든 피처를 사용하려면 None으로 설정
#
# Phase 1 종료 시점 결정 (VIF 분석 결과 기반):
#   - max_drawdown(VIF 12.09) 제외 — 다변량 중복 심각
#   - slope 제외 — cum_return과 페어와이즈 |r|=0.77로 중복
#   - adx_end, r2_end 제외 — "현재 시점" 정보는 Meta가 전이 예측에 활용
HMM_FEATURE_COLS = [
    'cum_return',       # 방향 + 크기 (VIF 6.16, 회색지대지만 핵심 피처)
    'volatility',       # 양방향 변동성 (VIF 6.62)
    'adx_mean',         # 추세 강도 평균 (VIF 2.29)
    'r2_mean',          # 추세 직선성 평균 (VIF 2.30)
    'up_candle_ratio',  # 양봉 비율 (VIF 1.72)
]

META_FEATURE_COLS = None  # Phase 3에서 확정 (현재 None = 9개 전체 + HMM 확률)


# ─── 메타 모델 (Phase 3에서 활성) ───────────────────────────────
META_MODEL_TYPE = 'logistic'   # 'logistic' | 'xgboost' | 'nn'
TS_SPLIT_N      = 5            # TimeSeriesSplit 분할 수
# TS_SPLIT_GAP은 WINDOW_SIZE에 의존하므로 사용처에서 직접 참조


# ─── 포지션 사이저 (Phase 4에서 활성) ───────────────────────────
POSITION_MODE          = 'net'   # 'net' | 'dual'
MIN_POSITION_THRESHOLD = 0.1
REBALANCE_THRESHOLD    = 0.15


# ─── 워밍업 / 데이터 기간 (검증 스크립트에서 사용) ──────────────
VERIFY_START = "2020-01-01"     # 검증 스크립트 시작일
VERIFY_END   = "2025-12-31"     # 검증 스크립트 종료일
