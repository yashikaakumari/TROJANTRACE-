"""Sandboxed worker for TrojanTrace X.

``sandbox_main`` is the only code that runs inside the container, next to the
untrusted file; it uses the standard library only. Everything else runs on
the worker host and never opens the untrusted file.
"""
