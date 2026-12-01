import argparse
from lib.search_utils import tokenize, load_json_file
from lib.keyword_search import BM25_K1, BM25_B, build_command, InvertedIndex, bm25_idf_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    build_parser = subparsers.add_parser("build", help="Build the inverted index")
    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    build_parser.add_argument("--rebuild", action="store_true", help="Rebuild the inverted index")
    tf_parser = subparsers.add_parser("tf", help="Get term frequency for a document")
    tf_parser.add_argument("id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to get frequency for")
    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency for a term")
    idf_parser.add_argument("term", type=str, help="Term to get IDF")
    tf_idf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF for a term in a document")
    tf_idf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_idf_parser.add_argument("term", type=str, help="Term to get TF-IDF for")
    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")
    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 B parameter")
    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()
    inverted_index = InvertedIndex({}, {}, {}, {})

    match args.command:
        case "search":
            print("Searching for: " + args.query)
            try:
                inverted_index.load()
            except FileNotFoundError:
                print("Cache files not found. Please build the index first.")
                inverted_index.build()
                inverted_index.save()
            query_tokens = tokenize(args.query)
            matched_ids = set()
            for token in query_tokens:
                movie_ids = inverted_index.get_document(token)
                matched_ids.update(movie_ids)
                if len(matched_ids) >= 5:
                    break
            results = [inverted_index.docmap[id] for id in sorted(matched_ids)[:5]]
            print(f"Results for token '{args.query}':")
            for i, result in enumerate(results, 1):
                print(str(i) + ". " + result["title"])
        case "build":
            build_command()
        case "tf":
            inverted_index.load()
            term = tokenize(args.term)[0]
            print(inverted_index.get_tf(args.id, term))
        case "idf":
            inverted_index.load()
            term = tokenize(args.term)[0]
            idf = inverted_index.get_idf(term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            inverted_index.load()
            term = tokenize(args.term)[0]
            tf_idf = inverted_index.get_tf(args.doc_id, term) * inverted_index.get_idf(term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
        case "bm25idf":
            inverted_index.load()
            bm25idf = bm25_idf_command(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")
        case "bm25tf":
            inverted_index.load()
            bm25tf = inverted_index.get_bm25_tf(args.doc_id, args.term)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}")
        case "bm25search":
            inverted_index.load()
            results = inverted_index.bm25_search(args.query, 5)
            i = 0
            for doc_id, score in results:
                i += 1
                print(f"{i}. ({doc_id}) {inverted_index.docmap[doc_id]['title']} - Score: {score:.2f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
