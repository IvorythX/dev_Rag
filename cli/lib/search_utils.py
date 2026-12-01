import json
import string
from nltk.stem import PorterStemmer


def load_stop_words(file_path: str) -> set:
    """
    Load a stop words file and return its content as a set.

    Args:
        file_path (str): The path to the stop words file.
    Returns:
        set: A set of stop words.
    """
    with open(file_path, "r") as f:
        return {
            word.lower().translate(str.maketrans("", "", string.punctuation))
            for word in f.read().splitlines()
        }


STOP_WORDS = set(load_stop_words("data/stopwords.txt"))
STEMMER = PorterStemmer()


def tokenize(s: str) -> list:
    """
    Tokenize a string into a list of words.

    Args:
        s (str): The input string.
    Returns:
        list: A list of tokens.
    """
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    query_tokens = [q for q in s.split() if q not in STOP_WORDS]
    query_tokens = [STEMMER.stem(q) for q in query_tokens]
    return query_tokens


def load_movies(file_path: str) -> list:
    """
    Load a movies file and return its content as a list.

    Args:
        file_path (str): The path to the movies file.
    Returns:
        list: A list of movies.
    """
    with open(file_path, "r") as f:
        data = json.load(f)
    return data["movies"]


def load_json_file(file_path: str, query: str) -> dict:
    """
    Load a JSON file and return its content as a dictionary.

    Args:
        file_path (str): The path to the JSON file.
        query (str): The search query.

    Returns:
        movie_list: list: A list of movies that match the search query.
    """
    """
    Step:
    lower_case the query and remove punctuation
    Split the query into tokens
    Iterate through the movies in the JSON file
    """
    stemmer = PorterStemmer()
    with open(file_path, "r") as f:
        data = json.load(f)
        query_tokens = tokenize(query)
        stop_words = load_stop_words("data/stopwords.txt")
        query_tokens = [q for q in query_tokens if q not in stop_words]
        query_tokens = [stemmer.stem(q) for q in query_tokens]
        return [movie["title"] for movie in data["movies"] if any(q in movie["title"].lower().translate(str.maketrans("", "", string.punctuation)) for q in query_tokens)]

