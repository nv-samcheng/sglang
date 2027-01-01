# SPDX-License-Identifier: Apache-2.0
"""Early release is a compile-time choice in the native Ergo decode kernels."""


def active():
    from sgl_nvidia_mega.ergo.decode.policy import active as enabled

    return enabled()


def config_has_field() -> bool:
    return False


def supported() -> str:
    return ""


def early_release():
    from sgl_nvidia_mega.ergo.decode.policy import plan_with

    return plan_with(early=True)


__all__ = ["active", "config_has_field", "early_release", "supported"]
