"""Tests for the AI Knowledge Base Chatbot. Run: python -m unittest test_main -v"""
import unittest

from main import chunk_document, cosine_similarity, load_demo_kb, tokenize


class TestChatbot(unittest.TestCase):
    def test_tokenize_lowercases_and_splits(self):
        self.assertEqual(tokenize("Hello, World!"), ["hello", "world"])

    def test_chunk_document_splits_sentences(self):
        chunks = chunk_document("One. Two. Three. Four.", sentences_per_chunk=2)
        self.assertEqual(len(chunks), 2)

    def test_cosine_similarity_identical_vectors(self):
        vec = {"python": 1.0, "react": 2.0}
        self.assertAlmostEqual(cosine_similarity(vec, vec), 1.0, places=5)

    def test_demo_kb_answers_leave_question(self):
        kb = load_demo_kb()
        answer = kb.answer("How many leave days do employees get?")
        self.assertIn("Source:", answer)


if __name__ == "__main__":
    unittest.main()
