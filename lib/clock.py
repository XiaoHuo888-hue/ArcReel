"""可注入的时钟：轮询、重试、退避等「等待」逻辑统一经由 Clock 读表与睡眠。

生产代码一律以 ``clock: Clock = SYSTEM_CLOCK`` 形参接收时钟（构造参数或关键字参数），
默认值即系统时钟，不改生产行为；测试传入 ``tests/fakes.py`` 的假时钟即可让等待逻辑
在虚拟时间里跑完，无需 patch ``asyncio.sleep`` / ``time.monotonic``。
"""

from __future__ import annotations

import asyncio
import time
from typing import Protocol


class Clock(Protocol):
    """等待逻辑依赖的最小时钟面：读单调表 + 异步睡眠。"""

    def monotonic(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """生产时钟：直接转发到 ``time.monotonic`` / ``asyncio.sleep``。"""

    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


SYSTEM_CLOCK: Clock = SystemClock()
