"""Add-on decode pause policies.

Each module here defines a subclass of `decode_pause.Policy` named `POLICY`.
Select it with SGLANG_OPT_ERGO_DECODE_PAUSE=<module>,key=value.

To run the same file in a simulator that loads decode_pause.py standalone,
import the base classes like this:

    try:
        from ..decode_pause import Policy
    except ImportError:
        from decode_pause import Policy
"""
