"""Safe control-flow errors shared by library and publication graph nodes."""


class StopResearch(Exception):
    """Carry a safe user-facing stop reason across a graph node boundary."""

    def __init__(self, message: str, status: str = "stopped"):
        super().__init__(message)
        self.status = status
