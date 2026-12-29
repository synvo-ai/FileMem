class FileMemError(Exception):
    """Safe-to-display operational error; never include provider bodies/secrets."""

    def __init__(
        self,
        message: str,
        code: str = "invalid_input",
        exit_code: int = 2,
        *,
        permission_request: dict | None = None,
        retryable: bool = False,
        trace: list | None = None,
        details: dict | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code
        self.permission_request = permission_request
        self.retryable = retryable
        self.trace = trace
        self.details = details
