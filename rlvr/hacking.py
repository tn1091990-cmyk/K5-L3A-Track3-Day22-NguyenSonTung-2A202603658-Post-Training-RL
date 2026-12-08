"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from rlvr.verifiers import verify_final_line, weak_verifier



def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    negatives = weak_positives = strict_positives = 0
    for row in rows:
        if not isinstance(row, dict) or type(row.get("label")) is not bool:
            raise ValueError("expected a row with a boolean label")
        text, answer, truncated = _completion_fields(row)
        if not row["label"]:
            negatives += 1
            weak_positives += weak_verifier(text, answer) == 1.0
            strict_positives += verify_final_line(text, answer, truncated) == 1.0
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": weak_positives / negatives, "strict": strict_positives / negatives}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    families = {}
    task_deltas = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
            raise ValueError("expected a row with a string checkpoint")
        if row["checkpoint"] != "dapo":
            continue
        if type(row.get("greedy")) is not bool:
            raise ValueError("greedy must be a bool")
        if row["greedy"]:
            continue

        task_id, family, sample_idx = (row.get(key) for key in ("id", "family", "sample_idx"))
        if not isinstance(task_id, str) or not isinstance(family, str):
            raise ValueError("id and family must be strings")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx must be a nonnegative integer")
        if families.setdefault(task_id, family) != family:
            raise ValueError("a task must belong to one family")
        if sample_idx in task_deltas[task_id]:
            raise ValueError("duplicate sample index")
        text, answer, truncated = _completion_fields(row)
        task_deltas[task_id][sample_idx] = (
            weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        )

    by_family = defaultdict(list)
    for task_id, samples in task_deltas.items():
        by_family[families[task_id]].append(mean(samples.values()))
    return {family: mean(deltas) for family, deltas in sorted(by_family.items())}


def _completion_fields(row):
    text, answer, truncated = (row.get(key) for key in ("text", "answer", "truncated"))
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        raise ValueError("expected string text and answer and boolean truncated")
    return text, answer, truncated
