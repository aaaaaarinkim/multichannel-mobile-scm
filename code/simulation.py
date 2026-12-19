"""
멀티채널(Qoo10 JP · Amazon US) 모바일 SCM 시스템
30일 × 500회 몬테카를로 비교 시뮬레이션 (기존 경험적 발주 vs. 제안 ROP-S 모델)

실행 방법:
    python code/simulation.py

입출력:
    - 입력: data/scm_parameters.csv (같은 폴더 또는 상위 data/ 폴더에서 자동 탐색)
    - 출력: simulation_results.csv (요약 표)

참고:
    본 스크립트는 최종보고서 5절·6.2절에 정의된 수리 모델(포아송 수요 σ_d = √d,
    보충 리드타임 L = 7일·σ_L = 1.2일, CSL 95%·Z = 1.65, MOQ·PackSize 제약)을
    그대로 재현할 수 있도록 구성한 시뮬레이션 참조 코드입니다.
    초기 재고 및 경험적 발주 임계치 설정에 따라 세부 수치는 보고서 표와 다소 차이가
    발생할 수 있습니다.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. 재고 통제 수리 모델 (보고서 5절)
# ---------------------------------------------------------------------------
def calc_rop_params(
    d: float,
    lead_time_mean: float = 7.0,
    lead_time_std: float = 1.2,
    z_value: float = 1.65,
    coverage_days: int = 21,
) -> Tuple[int, int, int]:
    """포아송 수요(sigma_d = sqrt(d)) 가정 하에 SS, ROP, S를 산출한다."""
    sigma_d = math.sqrt(d)
    ss = math.ceil(
        z_value * math.sqrt(lead_time_mean * (sigma_d**2) + (d**2) * (lead_time_std**2))
    )
    rop = math.ceil(d * lead_time_mean + ss)
    s_level = math.ceil(d * coverage_days + ss)
    return ss, rop, s_level


def ceil_to_pack(qty: float, pack_size: int) -> int:
    """MOQ·포장단위(PackSize) 올림 제약 적용."""
    if pack_size <= 1:
        return int(math.ceil(qty))
    return int(math.ceil(qty / pack_size) * pack_size)


def calc_order_qty(
    ip: int,
    rop: int,
    s_level: int,
    moq: int = 50,
    pack_size: int = 10,
) -> int:
    """조건부 최종 발주수량(Q): IP > ROP이면 0, 이하이면 MOQ·PackSize 반영."""
    if ip > rop:
        return 0
    raw_qty = max(moq, max(0, s_level - ip))
    return ceil_to_pack(raw_qty, pack_size)


# ---------------------------------------------------------------------------
# 2. 30일 × 500회 몬테카를로 시뮬레이션
# ---------------------------------------------------------------------------
def sample_lead_time(
    rng: np.random.Generator, mean: float = 7.0, std: float = 1.2
) -> int:
    """보충 리드타임 샘플링 (최소 1일 보장)."""
    return max(1, int(round(rng.normal(mean, std))))


def simulate_sku(
    d: float,
    rop: int,
    s_level: int,
    moq: int = 50,
    pack_size: int = 10,
    lead_time_mean: float = 7.0,
    lead_time_std: float = 1.2,
    horizon_days: int = 30,
    n_runs: int = 500,
    policy: str = "proposed",
    seed: int = 42,
) -> Dict[str, float]:
    """
    단일 SKU에 대해 기존 경험적 발주(empirical) 또는 제안 ROP-S(proposed) 정책의
    30일 운영 성과(결품률, 평균재고, 발주횟수)를 500회 반복 평균으로 반환한다.

    policy:
      - "proposed":  IP = On-Hand + On-Order 기준, IP <= ROP 시 Q 발주
      - "empirical": On-Order(입고예정량)를 반영하지 않고 현재고(On-Hand)만 보고
                     임계치 이하일 때 중복 발주하는 수기 경험적 운영 방식
    """
    rng = np.random.default_rng(seed)

    stockout_days_total = 0
    avg_inv_runs: List[float] = []
    order_cnt_runs: List[int] = []

    for _ in range(n_runs):
        # 초기 재고: 발주 트리거가 작동하는 현실적 시점(ROP 직전 수준)에서 시작
        on_hand = max(0, rop - 1)
        pipeline: List[Tuple[int, int]] = []  # (arrival_day, qty)

        daily_inv_sum = 0.0
        order_count = 0

        for day in range(horizon_days):
            # 1) 당일 입고 처리
            arrived = sum(q for arr, q in pipeline if arr == day)
            if arrived:
                on_hand += arrived
                pipeline = [(arr, q) for arr, q in pipeline if arr != day]

            on_order = sum(q for _, q in pipeline)

            # 2) 일별 수요 발생 (포아송 분포)
            demand = int(rng.poisson(d))
            if demand > on_hand:
                stockout_days_total += 1
                on_hand = 0
            else:
                on_hand -= demand

            # 3) 정기 일간 검토(Daily Periodic Review) 및 발주 결정
            if policy == "proposed":
                ip = on_hand + on_order
                qty = calc_order_qty(ip, rop, s_level, moq=moq, pack_size=pack_size)
                if qty > 0:
                    lt = sample_lead_time(rng, lead_time_mean, lead_time_std)
                    pipeline.append((day + lt, qty))
                    order_count += 1
            elif policy == "empirical":
                # 수기 경험적 방식: 입고예정량(On-Order) 미반영으로 리드타임 중 중복 발주 발생
                if on_hand <= rop:
                    qty = ceil_to_pack(moq, pack_size)
                    lt = sample_lead_time(rng, lead_time_mean, lead_time_std)
                    pipeline.append((day + lt, qty))
                    order_count += 1
            else:
                raise ValueError(f"Unknown policy: {policy}")

            daily_inv_sum += on_hand

        avg_inv_runs.append(daily_inv_sum / horizon_days)
        order_cnt_runs.append(order_count)

    stockout_rate = (stockout_days_total / (horizon_days * n_runs)) * 100.0
    return {
        "stockout_rate_pct": round(stockout_rate, 2),
        "avg_inventory": round(float(np.mean(avg_inv_runs)), 1),
        "avg_orders": round(float(np.mean(order_cnt_runs)), 1),
    }


def find_params_csv() -> Path:
    """data/scm_parameters.csv 또는 현재 폴더의 scm_parameters.csv를 탐색한다."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir.parent / "data" / "scm_parameters.csv",
        script_dir / "scm_parameters.csv",
        Path.cwd() / "data" / "scm_parameters.csv",
        Path.cwd() / "scm_parameters.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "scm_parameters.csv 파일을 찾을 수 없습니다. data/ 폴더에 파일을 배치해 주세요."
    )


def main() -> None:
    params_path = find_params_csv()
    df = pd.read_csv(params_path)

    rows = []
    for idx, row in df.iterrows():
        sku = row["sku"]
        name = row["product_name"]
        d = float(row["daily_demand_d"])
        l_mean = float(row["lead_time_days_L"])
        l_std = float(row["lead_time_std_sigma_L"])
        z = float(row["z_value"])
        cov = int(row["coverage_days"])
        moq = int(row["moq"])
        pack = int(row["pack_size"])

        # CSV에 보고서 검증 모수(SS, ROP, S)가 있으면 사용, 없으면 수식으로 산출
        calc_ss, calc_rop, calc_s = calc_rop_params(d, l_mean, l_std, z, cov)
        ss = int(row["safety_stock_SS"]) if "safety_stock_SS" in df.columns else calc_ss
        rop = int(row["reorder_point_ROP"]) if "reorder_point_ROP" in df.columns else calc_rop
        s_level = int(row["order_up_to_S"]) if "order_up_to_S" in df.columns else calc_s

        base_res = simulate_sku(
            d=d,
            rop=rop,
            s_level=s_level,
            moq=moq,
            pack_size=pack,
            lead_time_mean=l_mean,
            lead_time_std=l_std,
            policy="empirical",
            seed=100 + idx,
        )
        prop_res = simulate_sku(
            d=d,
            rop=rop,
            s_level=s_level,
            moq=moq,
            pack_size=pack,
            lead_time_mean=l_mean,
            lead_time_std=l_std,
            policy="proposed",
            seed=100 + idx,
        )

        inv_red = (
            (base_res["avg_inventory"] - prop_res["avg_inventory"])
            / base_res["avg_inventory"]
            * 100.0
            if base_res["avg_inventory"] > 0
            else 0.0
        )
        ord_red = (
            (base_res["avg_orders"] - prop_res["avg_orders"])
            / base_res["avg_orders"]
            * 100.0
            if base_res["avg_orders"] > 0
            else 0.0
        )

        rows.append(
            {
                "SKU": sku,
                "상품명": name,
                "d": d,
                "SS": ss,
                "ROP": rop,
                "S": s_level,
                "기존_결품률(%)": base_res["stockout_rate_pct"],
                "제안_결품률(%)": prop_res["stockout_rate_pct"],
                "기존_평균재고": base_res["avg_inventory"],
                "제안_평균재고": prop_res["avg_inventory"],
                "재고감축률(%)": round(inv_red, 1),
                "기존_발주횟수": base_res["avg_orders"],
                "제안_발주횟수": prop_res["avg_orders"],
                "발주절감률(%)": round(ord_red, 1),
            }
        )

    result_df = pd.DataFrame(rows)
    out_path = Path(__file__).resolve().parent / "simulation_results.csv"
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=== 30일 × 500회 몬테카를로 비교 시뮬레이션 결과 ===")
    print(result_df.to_string(index=False))
    print(f"\n결과 저장 완료: {out_path}")


if __name__ == "__main__":
    main()