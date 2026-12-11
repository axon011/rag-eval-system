"""The API environment (requirements.txt) can import its embedding stack.

Regression: when ragas and mlflow left requirements.txt, nothing capped pyarrow
any more, the resolver picked a pyarrow that needs NumPy 2, and importing
sentence_transformers failed against the NumPy 1.26 that langchain 0.2 needs.
The unit tests never imported it, so only the Docker build caught it.
"""


def test_sentence_transformers_imports():
    import sentence_transformers  # noqa: F401
