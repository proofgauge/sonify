"""Prepare a render and its sidecars before replacing any existing files."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def check_outputs(destinations: Sequence[Path], inputs: Sequence[Path] = ()) -> None:
    """Catch aliases even when the outputs have not been created yet."""
    seen = [(path, path.resolve()) for path in inputs]
    for target in destinations:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Choose a regular output file: {target}")
        resolved = target.resolve()
        for other, known in seen:
            if (
                resolved == known
                or resolved in known.parents
                or known in resolved.parents
                or (target.is_file() and other.is_file() and target.samefile(other))
            ):
                raise ValueError(f"Choose separate input and output files: {target} and {other}")
        seen.append((target, resolved))


@contextmanager
def staged_outputs(
    destinations: Sequence[Path], *, inputs: Sequence[Path] = ()
) -> Iterator[dict[Path, Path]]:
    """Keep each temporary file on its destination filesystem and preserve its suffix."""
    targets = tuple(path.absolute() for path in destinations)
    sources = tuple(path.absolute() for path in inputs)
    check_outputs(targets, sources)
    with ExitStack() as stack:
        stages = []
        for target in targets:
            target.parent.mkdir(exist_ok=True, parents=True)
            folder = stack.enter_context(TemporaryDirectory(prefix=".sonify-", dir=target.parent))
            stages.append(Path(folder) / target.name)
        yield dict(zip(destinations, stages, strict=True))

        # Validate the entire set before the first rename, including any late aliases.
        check_outputs(targets, sources)
        for target, stage in zip(targets, stages, strict=True):
            if stage.is_symlink() or not stage.is_file() or not stage.stat().st_size:
                raise RuntimeError(f"No data produced for {target.name}")
            if target.is_file():
                stage.chmod(target.stat().st_mode & 0o777)
        for target, stage in zip(targets, stages, strict=True):
            stage.replace(target)


@contextmanager
def staged_output(destination: Path, *, inputs: Sequence[Path] = ()) -> Iterator[Path]:
    with staged_outputs((destination,), inputs=inputs) as stages:
        yield stages[destination]
