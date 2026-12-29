import argparse
import json

from .config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Query local HR policy evidence")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index").add_argument("--rebuild", action="store_true")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["ask", "simplify"], default="ask")
    args = parser.parse_args()
    settings = Settings.from_env()
    from .service import Embeddings, open_pipeline, prepare_index
    if args.command == "index":
        store, issues = prepare_index(settings, Embeddings(settings), args.rebuild)
        print(json.dumps({"chunks": len(store.chunks), "issues": issues}, ensure_ascii=False))
    else:
        print(open_pipeline(settings).ask(args.question, args.mode).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
