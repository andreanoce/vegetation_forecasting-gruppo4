"""Controlli condivisi sugli input applicativi."""


def require(condition, message):
    # Verifica una precondizione a runtime: a differenza di `assert`, resta attiva anche con `python -O`
    if not condition:
        raise ValueError(message)