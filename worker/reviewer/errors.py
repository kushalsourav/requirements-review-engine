class Cancelled(Exception):
    """The user cancelled the review (POST /reviews/:id/cancel). Never retried, never falls back to rules."""
