"""Shared utilities that do not depend on the finished assembler or its catalog."""

import hashlib


def need(test, message):
    if not test:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()
