"""Retry policy."""


class RetryPolicy:
    def __init__(self, retries, backoff=0.5):
        self.retries = retries
        self.backoff = backoff

    def delays(self):
        return [self.backoff * (2 ** n) for n in range(self.retries)]
