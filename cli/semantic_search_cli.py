import argparse

from lib.semantic_search import verify_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    verify_parser = subparsers.add_parser("verify", help="Verify the model")
    embed_text_parser = subparsers.add_parser("embed-text", help="Embed a text")
    embed_text_parser.add_argument("text", type=str, help="Text to embed")
    verify_embeddings_parser = subparsers.add_parser("verify-embeddings", help="Verify embeddings for the movie dataset")
    embed_query_parser = subparsers.add_parser("embed-query", help="Embed a query and find similar movies")
    embed_query_parser.add_argument("query", type=str, help="Query to embed and find similar movies")
    semantic_search_parser = subparsers.add_parser("search", help="Perform a semantic search")
    semantic_search_parser.add_argument("query", type=str, help="Query to search for")
    semantic_search_parser.add_argument("--limit", type=int, default=5, help="Number of results to return (default: 5)")
    
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            from lib.semantic_search import embed_text
            embed_text(args.text)
        case "verify-embeddings":
            from lib.semantic_search import verify_embeddings
            verify_embeddings()
        case "embed-query":
            from lib.semantic_search import embed_query_text
            embed_query_text(args.query)
        case "search":
            from lib.semantic_search import semantic_search
            semantic_search(args.query, args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
