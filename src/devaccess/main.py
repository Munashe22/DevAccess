"""Entry point for the system.

Run it:
    uv run python -m devaccess.main --help

Keep main() as control flow: parse arguments, then call into the agents. Business
logic belongs in src/devaccess/agents/ and src/devaccess/tools/.
"""

import argparse
import logging
import math

from devaccess.agents.supervisor import (
    MAX_BUDGET_USD,
    MAX_ITERATIONS,
    ConversationMemory,
    run_supervisor,
)

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """Build the command line parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        description="DevAccess: cited Swahili answers from development data and documents.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    uv run python -m devaccess.main --task "Kiwango cha vifo vya watoto nchini Kenya ni kipi?"
    uv run python -m devaccess.main --task "..." --max-iterations 6 --debug
""",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Continue a process-local conversation; enter /quit to finish",
    )
    parser.add_argument(
        "--task",
        help="The question to answer, normally in Swahili",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
        help=f"Shared model-call ceiling per turn (default: {MAX_ITERATIONS})",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=MAX_BUDGET_USD,
        help=f"Stop once estimated spend reaches this (default: {MAX_BUDGET_USD})",
    )
    parser.add_argument(
        "--turn-timeout",
        type=float,
        help="Optional time budget for each answer, in seconds",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Set the log level to DEBUG",
    )
    return parser


def run(
    task: str,
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
    max_seconds: float | None = None,
) -> str:
    """Run the system on one question.

    Both limits are arguments rather than constants buried in the loop because
    the eval harness and the benchmarks need to set them.

    Args:
        task: The question, normally in Swahili.
        max_iterations: Hard ceiling on model calls.
        max_budget_usd: Stop once estimated spend reaches this.
        max_seconds: Optional time budget for the turn.

    Returns:
        The answer in Swahili, or a note that a ceiling stopped the run.
    """
    result = run_supervisor(
        task, max_iterations=max_iterations, max_budget_usd=max_budget_usd, max_seconds=max_seconds
    )
    logger.debug(f"result: {result.to_dict()}")
    logger.info(
        f"{result.stop_reason}: {result.steps} steps, ${result.cost_usd:.4f}, "
        f"{result.latency_s:.1f}s"
    )
    return result.answer_sw


def _chat(
    first_task: str | None,
    max_iterations: int,
    max_budget_usd: float,
    max_seconds: float | None = None,
) -> None:
    """Run a single bounded-memory conversation until EOF or /quit."""
    memory = ConversationMemory()
    question = first_task
    while True:
        if question is None:
            try:
                question = input("Swali (/quit): ")
            except (EOFError, KeyboardInterrupt):
                return
        if question.strip() == "/quit":
            return
        if question.strip():
            result = run_supervisor(
                question,
                state=memory.get("cli"),
                max_iterations=max_iterations,
                max_budget_usd=max_budget_usd,
                max_seconds=max_seconds,
            )
            if result.state is not None:
                memory.put(result.state)
            print(result.answer_sw)
            logger.info("%s: %s steps, $%.4f", result.stop_reason, result.steps, result.cost_usd)
        question = None


def main() -> None:
    """Parse arguments and run the system."""
    parser = _build_parser()
    args = parser.parse_args()
    if args.turn_timeout is not None and (
        not math.isfinite(args.turn_timeout) or args.turn_timeout <= 0
    ):
        parser.error("turn timeout must be finite and positive")

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.chat:
        _chat(args.task, args.max_iterations, args.max_budget_usd, args.turn_timeout)
        return
    if not args.task:
        logger.error("no task given; see --help")
        return

    logger.info(f"task: {args.task!r}")
    print(run(args.task, args.max_iterations, args.max_budget_usd, args.turn_timeout))


if __name__ == "__main__":
    main()
