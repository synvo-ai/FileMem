"""Bounded independent frame work; results retain selector order."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor


def ordered_frames(selectors, work, decode, *, workers, check):
    """decode(selector, private_directory); check admission and delivery."""
    workers = min(4, max(1, int(workers)))
    pending = deque()

    def execute(index, selector):
        directory = work / f"frame-{index}"
        directory.mkdir()
        return decode(selector, directory)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="filemem-video") as pool:
        index = 0
        try:
            while index < len(selectors) or pending:
                while index < len(selectors) and len(pending) < workers:
                    check()
                    pending.append((index, pool.submit(execute, index, selectors[index])))
                    index += 1
                selected, future = pending.popleft()
                try:
                    result = future.result()
                except Exception as exc:
                    check()
                    yield selected, None, exc
                else:
                    check()
                    yield selected, result, None
        finally:
            for _, future in pending:
                future.cancel()
