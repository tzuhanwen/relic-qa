import logging
import sys
import typer
from typer import Argument

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

app = typer.Typer(
    help="Relic Code QA System",
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)


@app.callback()
def root(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        typer.echo("use `relic-qa ask <question>`")
        raise typer.Exit()


@app.command()
def ask(query: str = Argument(..., help="The question to ask.")):

    logger.debug(f"{query=}")

    from relic_qa.qa_chain import load_qa_chain

    qa = load_qa_chain()
    answer = qa.invoke(query)
    typer.echo("\n🧠 Answer:\n")
    typer.echo(answer)
