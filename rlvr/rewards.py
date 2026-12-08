from rlvr.verifiers import parse_final_line, verify_final_line

"""Conversational reward callbacks for TRL."""


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    # Pseudo-code
    # 1. Kiểm tra ba list cùng độ dài và cấu trúc completion -> ValueError.
    # 2. eos = hợp của eos_token_id và eos_token_ids trong kwargs (bỏ None).
    # 3. Với mỗi (completion, ans, ids):
    #        text = completion[0]["content"]
    #        truncated = len(ids) >= max_len và không có EOS nào trong ids
    #        điểm = verify_final_line(text, ans, truncated)
    # 4. return list điểm (float), đúng thứ tự batch.
    if not all(isinstance(batch, list) for batch in (completions, answer, completion_ids)):
        raise ValueError("completions, answer và completion_ids phải là list")
    if not len(completions) == len(answer) == len(completion_ids):
        raise ValueError("Ba danh sách phải có cùng độ dài")

    def is_token_id(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    max_len = kwargs.get("max_len", 128)
    if not is_token_id(max_len) or max_len == 0:
        raise ValueError("max_len phải là số nguyên dương")

    eos_token_id = kwargs.get("eos_token_id")
    eos_token_ids = kwargs.get("eos_token_ids")
    eos = set()

    if eos_token_id is not None:
        if not is_token_id(eos_token_id):
            raise ValueError("eos_token_id phải là số nguyên không âm hoặc None")
        eos.add(eos_token_id)

    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list) or not all(
            is_token_id(token_id) for token_id in eos_token_ids
        ):
            raise ValueError("eos_token_ids phải là list số nguyên không âm hoặc None")
        eos.update(eos_token_ids)

    rewards = []
    for index, (completion, expected, token_ids) in enumerate(
        zip(completions, answer, completion_ids)
    ):
        if (
            not isinstance(completion, list)
            or len(completion) != 1
            or not isinstance(completion[0], dict)
            or not isinstance(completion[0].get("content"), str)
        ):
            raise ValueError(f"Completion {index} phải chứa đúng một message có content kiểu str")

        if not isinstance(token_ids, list) or not all(
            is_token_id(token_id) for token_id in token_ids
        ):
            raise ValueError(f"completion_ids[{index}] phải là list số nguyên không âm")

        truncated = len(token_ids) >= max_len and eos.isdisjoint(token_ids)
        rewards.append(verify_final_line(completion[0]["content"], expected, truncated))

    return rewards


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    # Pseudo-code
    # 1. Kiểm tra cấu trúc completion như correctness_reward.
    # 2. Mỗi completion: 0.1 nếu parse_final_line(content) không phải None, ngược lại 0.0
    if not isinstance(completions, list):
        raise ValueError("completions phải là list")

    rewards = []
    for index, completion in enumerate(completions):
        if (
            not isinstance(completion, list)
            or len(completion) != 1
            or not isinstance(completion[0], dict)
            or not isinstance(completion[0].get("content"), str)
        ):
            raise ValueError(
                f"Completion {index} phải chứa đúng một message có content kiểu str"
            )

        content = completion[0]["content"]
        rewards.append(0.1 if parse_final_line(content) is not None else 0.0)

    return rewards


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra max_len, cache, token ID -> ValueError.
    # 2. start = max_len - cache
    # 3. Với mỗi list ids, L = len(ids):
    #        L <= start      -> 0.0
    #        start < L < max_len -> giảm tuyến tính từ 0 về -1
    #        L >= max_len    -> -1.0
    def is_nonnegative_int(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    if not is_nonnegative_int(max_len) or max_len == 0:
        raise ValueError("max_len phải là số nguyên dương")
    if not is_nonnegative_int(cache) or not 1 <= cache <= max_len:
        raise ValueError("cache phải là số nguyên thỏa 1 <= cache <= max_len")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list")

    start = max_len - cache
    penalties = []

    for index, token_ids in enumerate(completion_ids):
        if not isinstance(token_ids, list) or not all(
            is_nonnegative_int(token_id) for token_id in token_ids
        ):
            raise ValueError(f"completion_ids[{index}] phải là list số nguyên không âm")

        length = len(token_ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(-(length - start) / cache)

    return penalties
