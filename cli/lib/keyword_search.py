from collections import Counter

from lib.search_utils import tokenize, load_movies
import pickle
import math

BM25_K1 = 1.5
BM25_B = 0.75


class InvertedIndex:

    def __init__(self, index, docmap, term_frequencies, doc_lengths):
        self.index = index
        self.docmap = docmap
        self.term_frequencies = term_frequencies
        self.doc_lengths = doc_lengths

    def __add_document(self, doc_id, text):
        """Add a document to the inverted index."""
        tokens = tokenize(text)
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = Counter()
        for token in tokens:
            self.index.setdefault(token, set()).add(doc_id)
            self.term_frequencies[doc_id][token] += 1
        self.doc_lengths[doc_id] = len(tokens)

    def __get_avg_doc_length(self) -> float:
        """Calculate the average document length."""
        length_norm_avg = 0.0
        if self.doc_lengths:
            length_norm_avg = sum(self.doc_lengths.values()) / len(self.doc_lengths)
        return length_norm_avg

    def get_document(self, term):
        """
        Get the list of document IDs that contain the given term."""
        return sorted(list(self.index.get(term, set())))

    def build(self):
        """Build the inverted index from the movies dataset."""
        movie_list = load_movies("data/movies.json")
        for movie in movie_list:
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, f"{movie['title']} {movie['description']}")

    def save(self):
        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open("cache/term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open("cache/doc_lengths.pkl", "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        try:
            with open("cache/index.pkl", "rb") as f:
                self.index = pickle.load(f)
            with open("cache/docmap.pkl", "rb") as f:
                self.docmap = pickle.load(f)
            with open("cache/term_frequencies.pkl", "rb") as f:
                self.term_frequencies = pickle.load(f)
            with open("cache/doc_lengths.pkl", "rb") as f:
                self.doc_lengths = pickle.load(f)
        except FileNotFoundError:
            print("Cache files not found. Please build the index first.")
            self.build()
            self.save()

    def get_tf(self, doc_id, term):
        # print(self.term_frequencies)
        if doc_id not in self.term_frequencies:
            raise ValueError(f"Document ID {doc_id} not found in the index.")
        return self.term_frequencies[doc_id][term]

    def get_idf(self, term):
        idf = math.log((len(self.docmap) + 1) / (len(self.index[term]) + 1))
        return idf

    def get_bm25_idf(self, term: str) -> float:
        df = len(self.index.get(term, set()))
        bm25 = math.log((len(self.docmap) - df + 0.5) / (df + 0.5) + 1)
        return bm25

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        raw_tf = self.get_tf(doc_id, term)
        length_norm = 1 - b + b * (self.doc_lengths[doc_id] / self.__get_avg_doc_length())
        BM25_tf = (raw_tf * (k1 + 1)) / (raw_tf + k1 * length_norm)
        return BM25_tf

    def bm25(self, doc_id, term):
        tf = self.get_bm25_tf(doc_id, term)
        idf = self.get_bm25_idf(term)
        return tf * idf

    def bm25_search(self, query, limit):
        query = tokenize(query)
        scores = {}
        for term in query:
            doc_list = self.get_document(term)
            for doc_id in doc_list:
                scores[doc_id] = scores.get(doc_id, 0.0) + self.bm25(doc_id, term)
        sorted_score = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_score[:limit]

# def tokenize_term(term):


def build_command():
    inverted_index = InvertedIndex({}, {}, {}, {})
    inverted_index.build()
    inverted_index.save()


def bm25_idf_command(term: str):
    inverted_index = InvertedIndex({}, {}, {}, {})
    inverted_index.load()
    term = tokenize(term)[0]
    bm25 = inverted_index.get_bm25_idf(term)
    return float(bm25)


def bm25_tf_command(doc_id: str, term: str, k1=BM25_K1):
    inverted_index = InvertedIndex({}, {}, {}, {})
    inverted_index.load()
    term = tokenize(term)[0]
    bm25_tf = inverted_index.get_bm25_tf(doc_id, term, k1)
    return bm25_tf