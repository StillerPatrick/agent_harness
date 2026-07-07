import os

from dotenv import load_dotenv

from harness import Harness

load_dotenv()


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Please set OPENAI_API_KEY before running this test.")

    harness = Harness(model_name="gpt-5.4-mini", verbose=True)
    harness.add_task(
        "Who is the current president of the United States?"
    )
    harness.add_task(
        "Summarize the previous answer in five words."
    )


if __name__ == "__main__":
    main()
