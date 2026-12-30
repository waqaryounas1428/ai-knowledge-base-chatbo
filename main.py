"""
AI Knowledge Base Chatbot
=========================
A small RAG-style chatbot in pure Python (no API key, no internet).

How it works (the same idea real RAG systems use):
  1. LOAD    - read documents (text files, or built-in demo documents)
  2. CHUNK   - split each document into small pieces (chunks)
  3. INDEX   - turn every chunk into TF-IDF numbers (word importance)
  4. SEARCH  - for a question, find the chunk that matches best
               (cosine similarity between question and chunk)
  5. ANSWER  - reply using that chunk, and show the source document

Real products (ChatGPT with company files, support chatbots) do the
same steps, only with embeddings + an LLM writing the final sentence.
Here the answer is the best-matching chunk itself, so it runs anywhere.

Run:
    python main.py            # interactive menu
    python main.py --demo     # automatic demo with sample questions
"""

import math
import os
import re
import sys
from collections import Counter, defaultdict

# ----------------------------------------------------------------------
# 1. Built-in demo knowledge base (a small software company handbook)
# ----------------------------------------------------------------------
DEMO_DOCUMENTS = {
    "company_policy.txt": """
Our office timing is 9 AM to 6 PM, Monday to Friday. Saturday and Sunday
are weekly holidays. Employees get 14 paid leave days per year and 10 sick
leave days. Leave requests must be submitted at least two days in advance
through the HR portal. Salary is paid on the 5th of every month directly
into the employee bank account. The probation period for new employees is
three months. After probation, employees become permanent and get health
insurance for themselves and their family.
""",
    "remote_work.txt": """
Employees can work from home two days per week after completing probation.
Remote work requires a stable internet connection and availability on Slack
and Zoom during office hours. Team meetings are held every Monday at 10 AM
on Zoom. All code must be pushed to GitHub before the end of the day.
Laptops are provided by the company and must be returned when leaving.
""",
    "tech_stack.txt": """
Our main tech stack is React and Next.js on the frontend and Node.js with
Express on the backend. We also use Python with FastAPI for AI services.
Databases are PostgreSQL for structured data and MongoDB for flexible
documents. We deploy on AWS using Docker containers. Every pull request
needs one code review approval before merging into the main branch.
""",
    "hiring.txt": """
We hire Full-Stack Developers with React, Node.js and Python skills.
Fresh graduates are welcome to apply if they have strong projects on
GitHub. The interview process has three steps: a screening call, a
technical interview, and a final HR interview. Selected candidates get
an offer letter by email and can join immediately or within two weeks.
""",
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "when", "where",
    "who", "how", "why", "do", "does", "can", "i", "you", "we", "our",
    "my", "your", "to", "of", "in", "on", "for", "and", "or", "with",
    "me", "tell", "please", "about", "it", "this", "that", "be", "get",
}


def tokenize(text):
    """Lowercase words, remove punctuation and stopwords."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


# ----------------------------------------------------------------------
# 2. Chunking: split a document into overlapping sentence groups
# ----------------------------------------------------------------------
def chunk_document(text, sentences_per_chunk=2):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks = []
    for i in range(0, len(sentences), sentences_per_chunk):
        piece = " ".join(sentences[i:i + sentences_per_chunk])
        if piece:
            chunks.append(piece)
    return chunks


# ----------------------------------------------------------------------
# 3. TF-IDF index
# ----------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self):
        self.chunks = []          # list of (source_name, chunk_text)
        self.vectors = []         # TF-IDF vector per chunk (dict word->score)
        self.idf = {}             # word -> inverse document frequency

    def add_document(self, name, text):
        for piece in chunk_document(text):
            self.chunks.append((name, piece))

    def build_index(self):
        total = len(self.chunks)
        doc_freq = Counter()
        chunk_words = []
        for _name, piece in self.chunks:
            words = tokenize(piece)
            chunk_words.append(words)
            for word in set(words):
                doc_freq[word] += 1
        # IDF: rare words are more informative than common words
        self.idf = {
            word: math.log((total + 1) / (count + 1)) + 1
            for word, count in doc_freq.items()
        }
        self.vectors = [self._vectorize(words) for words in chunk_words]

    def _vectorize(self, words):
        counts = Counter(words)
        vector = {}
        for word, count in counts.items():
            tf = count / max(len(words), 1)          # term frequency
            vector[word] = tf * self.idf.get(word, 1.0)
        return vector

    # ------------------------------------------------------------------
    # 4. Search: cosine similarity between question and every chunk
    # ------------------------------------------------------------------
    def search(self, question, top_k=3):
        q_vector = self._vectorize(tokenize(question))
        if not q_vector:
            return []
        scored = []
        for idx, vector in enumerate(self.vectors):
            score = cosine_similarity(q_vector, vector)
            if score > 0:
                scored.append((score, idx))
        scored.sort(reverse=True)
        results = []
        for score, idx in scored[:top_k]:
            source, text = self.chunks[idx]
            results.append({"score": score, "source": source, "text": text})
        return results

    # ------------------------------------------------------------------
    # 5. Answer: best chunk + source + confidence
    # ------------------------------------------------------------------
    def answer(self, question):
        results = self.search(question)
        if not results or results[0]["score"] < 0.20:
            return ("I could not find this in the knowledge base. "
                    "Try asking about office timing, leave, salary, "
                    "remote work, tech stack, or hiring.")
        best = results[0]
        confidence = min(round(best["score"] * 100), 99)
        return (f"{best['text']}\n"
                f"   [Source: {best['source']} | match: {confidence}%]")


def cosine_similarity(vec_a, vec_b):
    common = set(vec_a) & set(vec_b)
    if not common:
        return 0.0
    dot = sum(vec_a[w] * vec_b[w] for w in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ----------------------------------------------------------------------
# Loading documents: demo data, or .txt files from a folder
# ----------------------------------------------------------------------
def load_demo_kb():
    kb = KnowledgeBase()
    for name, text in DEMO_DOCUMENTS.items():
        kb.add_document(name, text)
    kb.build_index()
    return kb


def load_folder_kb(folder):
    kb = KnowledgeBase()
    found = 0
    for filename in sorted(os.listdir(folder)):
        if filename.lower().endswith(".txt"):
            path = os.path.join(folder, filename)
            with open(path, encoding="utf-8", errors="ignore") as f:
                kb.add_document(filename, f.read())
            found += 1
    if found == 0:
        return None
    kb.build_index()
    return kb


# ----------------------------------------------------------------------
# Demo + interactive chat
# ----------------------------------------------------------------------
DEMO_QUESTIONS = [
    "What is the office timing?",
    "How many paid leave days do employees get?",
    "When is salary paid?",
    "Can I work from home?",
    "What tech stack does the company use?",
    "How does the hiring interview process work?",
    "Do you offer free pizza on Fridays?",
]


def run_demo(kb):
    print(f"Knowledge base ready: {len(kb.chunks)} chunks indexed.\n")
    for question in DEMO_QUESTIONS:
        print(f"You : {question}")
        print(f"Bot : {kb.answer(question)}\n")


def run_chat(kb):
    print(f"Knowledge base ready: {len(kb.chunks)} chunks indexed.")
    print("Ask a question, or type 'exit' to quit.\n")
    while True:
        try:
            question = input("You : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if question.lower() in {"exit", "quit", "bye"}:
            print("Bot : Bye! Good luck with your job search.")
            break
        if question:
            print(f"Bot : {kb.answer(question)}\n")


def main():
    print("=" * 60)
    print("  AI KNOWLEDGE BASE CHATBOT  (RAG-style, no API key)")
    print("=" * 60)

    if "--demo" in sys.argv:
        run_demo(load_demo_kb())
        return

    print("1. Demo company handbook (built-in documents)")
    print("2. My own .txt files from a folder")
    choice = input("Choose 1 or 2 (Enter = demo): ").strip()

    if choice == "2":
        folder = input("Folder path with .txt files: ").strip()
        if not os.path.isdir(folder):
            print("Folder not found. Using demo documents instead.")
            kb = load_demo_kb()
        else:
            kb = load_folder_kb(folder)
            if kb is None:
                print("No .txt files found there. Using demo documents.")
                kb = load_demo_kb()
    else:
        kb = load_demo_kb()

    run_chat(kb)


if __name__ == "__main__":
    main()
