from __future__ import annotations


class CliError(Exception):
    """可预期的 CLI 错误，避免把 traceback 暴露给日常使用者。"""

    def __init__(self, message: str, *, exit_code: int = 2, payload: object | None = None) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.payload = payload

