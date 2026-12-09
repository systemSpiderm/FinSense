"""Validate study-owned output paths without changing legitimate resume directories."""
from __future__ import annotations

import os
from pathlib import Path
import stat


def validate_output_root(study_root):
    """Reject an explicit root symlink before resolution, including dangling links."""
    root = Path(study_root).absolute()
    if root.is_symlink():
        raise ValueError(f'Unsafe symbolic-link output root (read-only): {root}')
    if root.exists() and not root.is_dir():
        raise ValueError(f'Output root is not a directory: {root}')
    return root.resolve()


def validate_write_destination(destination, study_root, *, directory=False):
    """Reject traversal, symlinks, hard-linked files and non-regular destinations.

    The authorized root may have a canonical filesystem alias (for example /tmp).
    Child paths are checked lexically before resolution. This is single-writer
    validation, not protection against concurrent filesystem replacement.
    """
    root = Path(study_root).absolute()
    validate_output_root(root)
    candidate = Path(destination)
    if '..' in candidate.parts:
        raise ValueError('Output path contains traversal components')
    candidate = candidate.absolute() if candidate.is_absolute() else root/candidate
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        try:
            relative = candidate.relative_to(root.resolve())
        except ValueError as error:
            raise ValueError('Output path escapes the authorized study root') from error
    canonical = root.resolve()
    current = canonical
    for part in relative.parts:
        current = current/part
        if current.is_symlink():
            raise ValueError(f'Unsafe symbolic-link output path: {current}')
        if current.exists():
            info = current.stat()
            if current != canonical/relative and not stat.S_ISDIR(info.st_mode):
                raise ValueError(f'Output parent is not a directory: {current}')
            if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
                raise ValueError(f'Unsafe hard-linked output file: {current}')
            if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise ValueError(f'Unsafe output file type: {current}')
    result = canonical/relative
    if result.exists() and (result.is_dir() != directory):
        raise ValueError(f'Unexpected output destination type: {result}')
    if not relative.parts and not directory:
        raise ValueError('Expected an artifact destination, not the study root')
    return result


def validate_output_tree(study_root):
    """Inspect existing descendants without following symbolic-link directories."""
    root = Path(study_root)
    validate_output_root(root)
    if not root.exists():
        return
    for parent, directories, files in os.walk(root, followlinks=False):
        for name in directories:
            validate_write_destination(Path(parent)/name, root, directory=True)
        for name in files:
            validate_write_destination(Path(parent)/name, root)


def safe_replace(source, destination, study_root):
    source = validate_write_destination(source, study_root)
    destination = validate_write_destination(destination, study_root)
    os.replace(source, destination)


def safe_unlink(path, study_root):
    validate_write_destination(path, study_root).unlink(missing_ok=True)
