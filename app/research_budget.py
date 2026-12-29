"""Task-local budgets used only while gathering code examples."""
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


class ResearchBudgetExceeded(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__('案例检索活动时间预算已用尽' if code == 'time_budget_exceeded' else '案例检索模型请求预算已用尽')


@dataclass
class ResearchBudget:
    seconds: float = 180
    max_model_requests: int = 20
    started: float = field(default_factory=lambda: time.monotonic())
    quota_wait_seconds: float = 0
    model_requests: int = 0

    def snapshot(self):
        wall = time.monotonic() - self.started
        return {'active_seconds': round(max(0, wall - self.quota_wait_seconds), 1),
                'quota_wait_seconds': round(self.quota_wait_seconds, 1), 'wall_seconds': round(wall, 1),
                'model_requests': self.model_requests, 'active_budget_seconds': self.seconds,
                'model_request_limit': self.max_model_requests}

    def remaining(self):
        remaining = self.seconds - (time.monotonic() - self.started - self.quota_wait_seconds)
        if remaining <= 0:
            raise ResearchBudgetExceeded('time_budget_exceeded')
        return remaining

    def model_timeout(self, default):
        timeout = min(default, self.remaining())
        if self.model_requests >= self.max_model_requests:
            raise ResearchBudgetExceeded('model_budget_exceeded')
        self.model_requests += 1
        return timeout


_budget = ContextVar('code_research_budget', default=None)


def current_budget():
    return _budget.get()


def model_request_timeout(default=120):
    budget = current_budget()
    return budget.model_timeout(default) if budget else default


@contextmanager
def research_budget(budget=None):
    value = budget or ResearchBudget()
    token = _budget.set(value)
    try:
        yield value
    finally:
        _budget.reset(token)


@contextmanager
def quota_wait():
    budget = current_budget()
    started = time.monotonic()
    try:
        yield
    finally:
        if budget:
            budget.quota_wait_seconds += time.monotonic() - started
