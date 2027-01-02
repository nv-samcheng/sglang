import contextlib
import os
import sys


def _launched_by_sglang_entrypoint() -> bool:
    main = sys.modules["__main__"]
    spec = getattr(main, "__spec__", None)
    if spec is not None:
        return spec.name == "sglang.launch_server"
    # __file__ is unset in an interactive session.
    return os.path.basename(vars(main).get("__file__") or "") == "sglang"


@contextlib.contextmanager
def skip_main_reimport_in_spawned_workers():
    """Do not re-run sglang's launcher as __main__ in spawned uvicorn workers.

    The re-import (torch, transformers) can outlast the worker health-check
    timeout. Workers import the app by string, so they need nothing from it.
    A user's own launcher script still runs in every worker.

    This applies to every spawn child of the supervisor. SGLang's launcher
    modules define no process targets, so no child needs to import them.
    """
    if not _launched_by_sglang_entrypoint():
        yield
        return

    # spawn looks up the module name first, then falls back to its script path.
    # Keep both absent from the launch data, including for replacement workers.
    main = vars(sys.modules["__main__"])
    keys = ("__spec__", "__file__")
    saved = {key: main[key] for key in keys if key in main}
    try:
        main.update(dict.fromkeys(keys))
        yield
    finally:
        for key in keys:
            if key in saved:
                main[key] = saved[key]
            else:
                main.pop(key, None)
