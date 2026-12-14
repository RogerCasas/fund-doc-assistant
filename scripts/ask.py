"""
Ask the assistant one question from the command line (no server needed).

PLAN
  Build the same Assistant the API uses (env vars in answer/pipeline.py), ask, and
  print the answer, its citations and whether it was refused.
  Run:  python scripts/ask.py "Quin és el SRI de Cobas Renta?" --lang ca
"""

import argparse
import sys

from fund_doc_assistant.answer.pipeline import Assistant


# GOAL:   one question → printed answer with sources.
# HOW:    Assistant.from_env().ask(); errors from Ollama or a missing corpus are printed.
# RESULT: exit 0 with the answer, or 1 with what to fix.
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--lang", choices=["ca", "es", "en"], default="es")
    args = parser.parse_args()
    try:
        result = Assistant.from_env().ask(args.question, args.lang)
    except (FileNotFoundError, RuntimeError) as error:
        print(error)
        return 1
    print(result.answer)
    if result.refused:
        print("\n(refused: personal advice)")
    for document, page in result.citations:
        print(f"  - {document}, p. {page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
