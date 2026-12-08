"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from statistics import mean



def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("expected integers with 1 <= k <= n and 0 <= c <= n")
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(mapping, dict) for mapping in (a, b, families)):
        raise ValueError("expected three dictionaries")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("expected matching, nonempty ID sets")
    if type(iters) is not int or iters <= 0 or type(seed) is not int:
        raise ValueError("expected positive integer iters and integer seed")
    if any(not isinstance(task_id, str) or not task_id for task_id in a):
        raise ValueError("expected nonempty string IDs")

    by_family = defaultdict(list)
    for task_id in sorted(a):
        family = families[task_id]
        if not isinstance(family, str) or not family:
            raise ValueError("expected nonempty family name")
        for value in (a[task_id], b[task_id]):
            if type(value) not in (int, float) or (
                type(value) is float and not math.isfinite(value)
            ):
                raise ValueError("expected finite scores")
        by_family[family].append(a[task_id] - b[task_id])

    strata = [by_family[family] for family in sorted(by_family)]
    rng = random.Random(seed)
    draws = sorted(
        mean(group[rng.randrange(len(group))] for group in strata for _ in group)
        for _ in range(iters)
    )
    return (
        float(mean(delta for group in strata for delta in group)),
        float(draws[math.ceil(0.025 * iters) - 1]),
        float(draws[math.ceil(0.975 * iters) - 1]),
    )


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not rows:
        return {}
    if not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes)) or any(
        type(k) is not int or k <= 0 for k in k_list
    ):
        raise ValueError("expected a sequence of positive integer k values")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k values must be unique")

    checkpoints = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dictionary")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} must be a nonempty string")
        for key in ("greedy", "formatted", "truncated"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"{key} must be a bool")
        for key in ("sample_idx", "length", "correct"):
            if type(row.get(key)) is not int or row[key] < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if row["correct"] > 1:
            raise ValueError("correct must be 0 or 1")
        checkpoints[row["checkpoint"]][row["id"]].append(row)

    def aggregate(groups):
        all_rows = [row for group in groups for row in group]
        sample_counts = []
        for group in groups:
            samples = [row["correct"] for row in group if not row["greedy"]]
            sample_counts.append((len(samples), sum(samples)))
        return {
            **{f"pass_at_{k}": mean(pass_at_k(n, c, k) for n, c in sample_counts)
               for k in k_list},
            "greedy_accuracy": float(mean(row["correct"] for row in all_rows if row["greedy"])),
            "format_rate": float(mean(row["formatted"] for row in all_rows)),
            "truncation_rate": float(mean(row["truncated"] for row in all_rows)),
            "mean_length": float(mean(row["length"] for row in all_rows)),
        }

    result = {}
    for checkpoint, tasks in sorted(checkpoints.items()):
        by_family = defaultdict(list)
        for group in tasks.values():
            family = group[0]["family"]
            if any(row["family"] != family for row in group):
                raise ValueError("a task must belong to one family within a checkpoint")
            if len({row["sample_idx"] for row in group}) != len(group):
                raise ValueError("duplicate sample index")
            if sum(row["greedy"] for row in group) != 1 or len(group) < 2:
                raise ValueError("expected one greedy and at least one sampled completion")
            by_family[family].append(group)
        result[checkpoint] = aggregate(tasks.values())
        result[checkpoint]["by_family"] = {
            family: aggregate(groups) for family, groups in sorted(by_family.items())
        }
    return result
