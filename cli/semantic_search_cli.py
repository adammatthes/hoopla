#!/usr/bin/python3

import argparse

from semantic_search_lib import SemanticSearch, verify_model, embed_text

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_parser = subparsers.add_parser("verify", help="Displays the model used")

    embed_parser = subparsers.add_parser("embed_text", help="Embed text using a model")
    embed_parser.add_argument("text", type=str, help="Text to embed")

    args = parser.parse_args()

    match args.command:
        case 'verify':
            verify_model()
        case 'embed_text':
            embed_text(args.text)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
