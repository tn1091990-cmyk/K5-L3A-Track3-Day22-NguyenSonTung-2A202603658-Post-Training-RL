from rlvr.prompting import prompt_hash
from collections import defaultdict, deque
import json
from math import fsum

"""Split tasks and calibrate offline group sampling."""


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")

    precedence = {"+": 1, "-": 1, "*": 2}
    operators = []
    values = []
    expect_operand = True
    i = 0

    def reduce_operator() -> None:
        op = operators.pop()
        right = values.pop()
        left = values.pop()
        if op in ("+", "*") and right < left:
            left, right = right, left
        values.append(f"({left}{op}{right})")

    while i < len(expr):
        char = expr[i]
        if char.isspace():
            i += 1
            continue

        if expect_operand:
            if char == "(":
                operators.append(char)
                i += 1
                continue

            negative = char == "-"
            if negative:
                i += 1

            start = i
            while i < len(expr) and "0" <= expr[i] <= "9":
                i += 1
            if i == start:
                raise ValueError("Cần một literal số nguyên hoặc biểu thức trong ngoặc")

            digits = expr[start:i].lstrip("0") or "0"
            values.append(f"-{digits}" if negative and digits != "0" else digits)
            expect_operand = False
            continue

        if char == ")":
            while operators and operators[-1] != "(":
                reduce_operator()
            if not operators:
                raise ValueError("Dấu ')' không có dấu '(' tương ứng")
            operators.pop()
        elif char in precedence:
            while (
                operators
                and operators[-1] != "("
                and precedence[operators[-1]] >= precedence[char]
            ):
                reduce_operator()
            operators.append(char)
            expect_operand = True
        else:
            raise ValueError(f"Ký tự không hợp lệ tại vị trí {i}: {char!r}")

        i += 1

    if expect_operand:
        raise ValueError("Biểu thức thiếu toán hạng")

    while operators:
        if operators[-1] == "(":
            raise ValueError("Dấu '(' không có dấu ')' tương ứng")
        reduce_operator()

    return values[0]


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    splits = {"train_pool": [], "dev": [], "heldout": []}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    candidates = []

    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Dòng {index} phải là dict")

        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        source_split = row.get("split")

        if not isinstance(row_id, str) or not row_id:
            raise ValueError(f"Dòng {index} có id không hợp lệ")
        if not isinstance(family, str) or not family:
            raise ValueError(f"Dòng {index} có family không hợp lệ")
        if not isinstance(expr, str):
            raise ValueError(f"Dòng {index} có expr không hợp lệ")
        if not isinstance(prompt, list) or any(
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
            for message in prompt
        ):
            raise ValueError(f"Dòng {index} có prompt không hợp lệ")
        if not isinstance(source_split, str) or source_split not in priority:
            raise ValueError(f"Dòng {index} có split không hợp lệ")

        target_split = "heldout" if family in heldout_families else source_split
        if target_split == "heldout" and family not in heldout_families:
            raise ValueError(f"Dòng {index} có family không thuộc heldout")

        try:
            fingerprint = expr_fingerprint(expr)
            digest = prompt_hash(prompt)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Dữ liệu không hợp lệ ở dòng {index}") from exc

        sort_key = (row_id, priority[target_split], canonical_row)
        candidates.append((sort_key, target_split, digest, fingerprint, row))

    seen_ids = set()
    seen_prompts = set()
    seen_fingerprints = set()

    for sort_key, target_split, digest, fingerprint, row in sorted(
        candidates, key=lambda candidate: candidate[0]
    ):
        row_id = sort_key[0]
        if (
            row_id in seen_ids
            or digest in seen_prompts
            or fingerprint in seen_fingerprints
        ):
            continue

        splits[target_split].append(row)
        seen_ids.add(row_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")

    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên ít nhất 1")

    if p in (0, 1) or G == 1:
        return 1.0

    return p**G + (1.0 - p)**G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    def is_int(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    if not is_int(n) or n < 0:
        raise ValueError("n phải là số nguyên không âm")
    if not is_int(lo) or not is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("lo và hi phải là số nguyên thỏa 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách")

    seen_ids = set()
    eligible = []

    for index, row in enumerate(passrates):
        if not isinstance(row, dict):
            raise ValueError(f"Dòng {index} phải là dict")

        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        attempts = row.get("n", 8)

        if not isinstance(row_id, str) or not row_id:
            raise ValueError(f"Dòng {index} có id không hợp lệ")
        if row_id in seen_ids:
            raise ValueError(f"ID bị trùng: {row_id!r}")
        if not isinstance(family, str) or not family:
            raise ValueError(f"Dòng {index} có family không hợp lệ")
        if not is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"Dòng {index} có c ngoài miền [0, 8]")
        if not is_int(attempts) or attempts != 8:
            raise ValueError(f"Dòng {index} phải có n bằng 8 nếu trường này có mặt")

        seen_ids.add(row_id)
        if lo <= c <= hi:
            eligible.append((abs(c - 4), row_id, family))

    if len(eligible) < n:
        raise ValueError(f"Cần {n} dòng đủ điều kiện, chỉ có {len(eligible)}")
    if n == 0:
        return []

    eligible.sort()
    if not per_family:
        return [row_id for _, row_id, _ in eligible[:n]]

    ids_by_family = defaultdict(deque)
    for _, row_id, family in eligible:
        ids_by_family[family].append(row_id)

    active_groups = deque(ids_by_family[family] for family in sorted(ids_by_family))
    selected = []
    for _ in range(n):
        group = active_groups.popleft()
        selected.append(group.popleft())
        if group:
            active_groups.append(group)

    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên ít nhất 1")
    if not isinstance(ids, list):
        raise ValueError("ids phải là danh sách")

    # Kiểm tra toàn bộ passrates theo cùng quy tắc với select_training_ids.
    select_training_ids(passrates, n=0)
    counts_by_id = {row["id"]: row["c"] for row in passrates}

    seen_ids = set()
    probabilities = []
    for row_id in ids:
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Mỗi ID phải là chuỗi khác rỗng")
        if row_id in seen_ids:
            raise ValueError(f"ID bị trùng trong ids: {row_id!r}")
        if row_id not in counts_by_id:
            raise ValueError(f"Không tìm thấy ID trong passrates: {row_id!r}")

        seen_ids.add(row_id)
        probabilities.append(zero_std_prob(counts_by_id[row_id] / 8, G))

    return fsum(probabilities) / len(probabilities) if probabilities else 0.0
