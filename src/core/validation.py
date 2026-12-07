"""Controlli condivisi sugli input applicativi."""


def require(condition, message):
    if not condition:
        raise ValueError(message)
