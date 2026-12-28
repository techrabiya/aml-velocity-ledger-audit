from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
from typing import Dict, Iterable, List, Optional, Tuple

STRUCTURING_MIN = Decimal("45000")
STRUCTURING_MAX = Decimal("49999")
STRUCTURING_TOTAL_THRESHOLD = Decimal("140000")
STRUCTURING_MIN_COUNT = 3

VELOCITY_BURST_RATIO_THRESHOLD = Decimal("4.0")
VELOCITY_OUTFLOW_MULTIPLIER = Decimal("3.0")

DORMANT_DAYS_THRESHOLD = 90
DORMANT_REVERSAL_HOURS = 72
DORMANT_REVERSAL_PCT_THRESHOLD = Decimal("0.80")

RISK_WEIGHTS: Dict[str, int] = {
    "STRUCTURING_SPLIT": 40,
    "VELOCITY_SPIKE": 35,
    "DORMANT_DRAIN": 25,
}


@dataclass(frozen=True)
class Transaction:
    tx_id: str
    account_id: str
    amount: Decimal
    direction: str  # "CREDIT" or "DEBIT"
    timestamp_utc: datetime
    is_reversal: bool = False


def parse_timestamp_utc(value: str | datetime) -> datetime:
    """Parse any ISO-8601 timestamp (including Z or timezone offsets) into UTC."""
    if isinstance(value, datetime):
        dt = value
    else:
        raw = str(value).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_decimal_amount(value: object) -> Decimal:
    """Convert amount to Decimal safely and reject zero or negative values."""
    try:
        amt = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid amount value: {value!r}") from exc

    if amt <= Decimal("0"):
        raise ValueError(f"Amount must be strictly positive, got {amt}")
    return amt.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def decimal_median(values: List[Decimal]) -> Decimal:
    """Exact Decimal median without float conversion."""
    if not values:
        return Decimal("0")
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return ((sorted_vals[mid - 1] + sorted_vals[mid]) / Decimal("2")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )


def normalize_and_deduplicate(raw_transactions: Iterable[dict]) -> Tuple[List[Transaction], List[dict]]:
    """
    Validate rows, enforce tx_id idempotency, and reject invalid/zero/negative amounts.
    Returns (valid_unique_transactions, rejected_rows).
    """
    seen_tx_ids: set[str] = set()
    valid: List[Transaction] = []
    rejected: List[dict] = []

    for row in raw_transactions:
        tx_id = str(row.get("tx_id", "")).strip()
        account_id = str(row.get("account_id", "")).strip()
        direction = str(row.get("direction", "")).strip().upper()

        if not tx_id or not account_id:
            rejected.append({"row": row, "reason": "MISSING_ID"})
            continue

        if tx_id in seen_tx_ids:
            # Idempotency: ignore duplicate tx_id
            rejected.append({"row": row, "reason": "DUPLICATE_TX_ID"})
            continue

        if direction not in {"CREDIT", "DEBIT"}:
            rejected.append({"row": row, "reason": "INVALID_DIRECTION"})
            continue

        try:
            amount = to_decimal_amount(row.get("amount"))
            ts_utc = parse_timestamp_utc(row.get("timestamp"))
        except ValueError as exc:
            rejected.append({"row": row, "reason": str(exc)})
            continue

        seen_tx_ids.add(tx_id)
        valid.append(
            Transaction(
                tx_id=tx_id,
                account_id=account_id,
                amount=amount,
                direction=direction,
                timestamp_utc=ts_utc,
                is_reversal=bool(row.get("is_reversal", False)),
            )
        )

    valid.sort(key=lambda t: (t.account_id, t.timestamp_utc, t.tx_id))
    return valid, rejected


def detect_structuring_split(txs: List[Transaction]) -> bool:
    """
    Rule 1: Within any rolling 24-hour window, >= 3 CREDIT transactions,
    each between 45,000 and 49,999 (inclusive), with total > 140,000.
    """
    candidates = [
        t for t in txs
        if t.direction == "CREDIT" and STRUCTURING_MIN <= t.amount <= STRUCTURING_MAX
    ]
    if len(candidates) < STRUCTURING_MIN_COUNT:
        return False

    window = timedelta(hours=24)
    left = 0
    running_total = Decimal("0")

    for right in range(len(candidates)):
        running_total += candidates[right].amount
        while candidates[right].timestamp_utc - candidates[left].timestamp_utc > window:
            running_total -= candidates[left].amount
            left += 1

        count_in_window = right - left + 1
        if count_in_window >= STRUCTURING_MIN_COUNT and running_total > STRUCTURING_TOTAL_THRESHOLD:
            return True

    return False


def detect_velocity_spike(txs: List[Transaction], reference_time_utc: datetime) -> bool:
    """
    Rule 2: Compare latest 1-hour transaction count against 7-day average hourly count.
    Flag VELOCITY_SPIKE if burst_ratio >= 4.0 AND latest 1-hour outflow > 3x 7-day median daily outflow.
    """
    one_hour_ago = reference_time_utc - timedelta(hours=1)
    seven_days_ago = reference_time_utc - timedelta(days=7)

    recent_1h_txs = [t for t in txs if one_hour_ago < t.timestamp_utc <= reference_time_utc]
    prior_7d_txs = [t for t in txs if seven_days_ago <= t.timestamp_utc <= one_hour_ago]

    recent_1h_count = Decimal(len(recent_1h_txs))
    if recent_1h_count == Decimal("0") or not prior_7d_txs:
        return False

    avg_hourly_count = Decimal(len(prior_7d_txs)) / Decimal("168")
    if avg_hourly_count == Decimal("0"):
        return False

    burst_ratio = recent_1h_count / avg_hourly_count

    recent_1h_outflow = sum(
        (t.amount for t in recent_1h_txs if t.direction == "DEBIT"),
        Decimal("0"),
    )

    daily_outflows: Dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    for t in prior_7d_txs:
        if t.direction == "DEBIT":
            day_key = t.timestamp_utc.date().isoformat()
            daily_outflows[day_key] += t.amount

    if not daily_outflows:
        return False
    outflow_values = list(daily_outflows.values())
    while len(outflow_values) < 7:
        outflow_values.append(Decimal("0"))

    median_7d_outflow = decimal_median(outflow_values)
    outflow_threshold = median_7d_outflow * VELOCITY_OUTFLOW_MULTIPLIER

    return burst_ratio >= VELOCITY_BURST_RATIO_THRESHOLD and recent_1h_outflow > outflow_threshold


def detect_dormant_drain(txs: List[Transaction]) -> bool:
    """
    Rule 3: If an account is dormant for >= 90 days, then becomes active with incoming CREDIT,
    and within 72 hours >= 80% of that fund is reversed/transferred out (DEBIT or is_reversal).
    """
    if len(txs) < 2:
        return False

    dormant_delta = timedelta(days=DORMANT_DAYS_THRESHOLD)
    reversal_delta = timedelta(hours=DORMANT_REVERSAL_HOURS)

    for i in range(1, len(txs)):
        gap = txs[i].timestamp_utc - txs[i - 1].timestamp_utc
        if gap >= dormant_delta:
            # Account just woke up at index i
            activation_time = txs[i].timestamp_utc
            window_end = activation_time + reversal_delta

            inflow_sum = Decimal("0")
            outflow_sum = Decimal("0")

            for j in range(i, len(txs)):
                if txs[j].timestamp_utc > window_end:
                    break
                if txs[j].direction == "CREDIT" and not txs[j].is_reversal:
                    inflow_sum += txs[j].amount
                elif txs[j].direction == "DEBIT" or txs[j].is_reversal:
                    outflow_sum += txs[j].amount

            if inflow_sum > Decimal("0") and (outflow_sum / inflow_sum) >= DORMANT_REVERSAL_PCT_THRESHOLD:
                return True

    return False


def compute_audit_id(account_id: str, risk_score: int, reason_codes: List[str], tx_ids: List[str]) -> str:
    """Deterministic SHA-256 content hash for audit reproducibility."""
    payload = {
        "account_id": account_id,
        "risk_score": risk_score,
        "reason_codes": reason_codes,
        "tx_ids": sorted(tx_ids),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16].upper()


def audit_accounts(
    raw_transactions: Iterable[dict],
    reference_time: Optional[str | datetime] = None,
) -> dict:
    """
    Main entry point. Returns structured audit output with deterministic scores,
    sorted reason_codes, status (FLAGGED/CLEARED), and content-hashed audit_id.
    """
    valid_txs, rejected = normalize_and_deduplicate(raw_transactions)

    if reference_time is not None:
        ref_utc = parse_timestamp_utc(reference_time)
    elif valid_txs:
        ref_utc = max(t.timestamp_utc for t in valid_txs)
    else:
        ref_utc = datetime.now(timezone.utc)

    by_account: Dict[str, List[Transaction]] = defaultdict(list)
    for tx in valid_txs:
        by_account[tx.account_id].append(tx)

    results: List[dict] = []
    for account_id in sorted(by_account.keys()):
        txs = by_account[account_id]
        reason_codes: List[str] = []

        if detect_structuring_split(txs):
            reason_codes.append("STRUCTURING_SPLIT")
        if detect_velocity_spike(txs, ref_utc):
            reason_codes.append("VELOCITY_SPIKE")
        if detect_dormant_drain(txs):
            reason_codes.append("DORMANT_DRAIN")

        reason_codes.sort()
        risk_score = min(100, sum(RISK_WEIGHTS[code] for code in reason_codes))
        status = "FLAGGED" if reason_codes else "CLEARED"
        tx_ids = [t.tx_id for t in txs]
        audit_id = compute_audit_id(account_id, risk_score, reason_codes, tx_ids)

        results.append(
            {
                "account_id": account_id,
                "status": status,
                "risk_score": risk_score,
                "reason_codes": reason_codes,
                "audit_id": audit_id,
                "tx_count": len(txs),
            }
        )

    return {
        "reference_time_utc": ref_utc.isoformat(),
        "accounts": results,
        "rejected_count": len(rejected),
        "rejected": rejected,
    }


def _run_edge_case_tests() -> None:
    """
    4+ edge-case tests:
    1) Timezone / Midnight crossing for 24h structuring window
    2) Duplicate tx_id idempotency
    3) Zero / Negative amount rejection
    4) CLEARED normal account
    """
    print("Running edge-case tests...")

    tx_tz = [
        {"tx_id": "T1", "account_id": "ACC_TZ", "amount": "48000", "direction": "CREDIT", "timestamp": "2026-12-27T23:30:00+05:30"},
        {"tx_id": "T2", "account_id": "ACC_TZ", "amount": "48000", "direction": "CREDIT", "timestamp": "2026-12-28T00:15:00+05:30"},
        {"tx_id": "T3", "account_id": "ACC_TZ", "amount": "49000", "direction": "CREDIT", "timestamp": "2026-12-28T10:00:00+05:30"},
    ]
    res_tz = audit_accounts(tx_tz)
    acc_tz = res_tz["accounts"][0]
    assert "STRUCTURING_SPLIT" in acc_tz["reason_codes"], f"Expected STRUCTURING_SPLIT, got {acc_tz}"
    assert acc_tz["risk_score"] == 40
    print("PASS Test 1: Timezone & Midnight crossing")

    tx_dup = [
        {"tx_id": "DUP1", "account_id": "ACC_DUP", "amount": "49000", "direction": "CREDIT", "timestamp": "2026-12-28T01:00:00Z"},
        {"tx_id": "DUP1", "account_id": "ACC_DUP", "amount": "49000", "direction": "CREDIT", "timestamp": "2026-12-28T02:00:00Z"},
        {"tx_id": "DUP1", "account_id": "ACC_DUP", "amount": "49000", "direction": "CREDIT", "timestamp": "2026-12-28T03:00:00Z"},
    ]
    res_dup = audit_accounts(tx_dup)
    acc_dup = res_dup["accounts"][0]
    assert acc_dup["tx_count"] == 1
    assert acc_dup["status"] == "CLEARED"
    assert res_dup["rejected_count"] == 2
    print("PASS Test 2: Duplicate tx_id idempotency")

    tx_invalid = [
        {"tx_id": "Z1", "account_id": "ACC_BAD", "amount": "0", "direction": "CREDIT", "timestamp": "2026-12-28T01:00:00Z"},
        {"tx_id": "N1", "account_id": "ACC_BAD", "amount": "-5000", "direction": "DEBIT", "timestamp": "2026-12-28T02:00:00Z"},
    ]
    res_invalid = audit_accounts(tx_invalid)
    assert len(res_invalid["accounts"]) == 0
    assert res_invalid["rejected_count"] == 2
    print("PASS Test 3: Zero/Negative amount rejection")

    tx_clean = [
        {"tx_id": "C1", "account_id": "ACC_CLEAN", "amount": "15000", "direction": "CREDIT", "timestamp": "2026-12-20T10:00:00Z"},
        {"tx_id": "C2", "account_id": "ACC_CLEAN", "amount": "4000", "direction": "DEBIT", "timestamp": "2026-12-22T12:00:00Z"},
    ]
    res_clean = audit_accounts(tx_clean)
    acc_clean = res_clean["accounts"][0]
    assert acc_clean["status"] == "CLEARED"
    assert acc_clean["risk_score"] == 0
    assert acc_clean["reason_codes"] == []
    print("PASS Test 4: CLEARED account")

    print("All 4 edge-case tests passed!")


if __name__ == "__main__":
    _run_edge_case_tests()
