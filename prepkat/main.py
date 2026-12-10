import typer

from prepkat.feed_flip import _feed_flip


def feed_flip() -> None:
    typer.run(_feed_flip)
