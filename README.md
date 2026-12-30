# AI Knowledge Base Chatbot

A RAG-style chatbot in pure Python — no API key, no internet, no libraries to install. It answers questions from documents and shows the source of every answer.

## What it does

Ask questions like "What is the office timing?" or "How many leave days do employees get?" and the chatbot finds the answer inside the documents, with the source file name and a match percentage.

## How it works (RAG in 5 steps)

Real RAG (Retrieval-Augmented Generation) systems — like ChatGPT answering from company files — work in these steps. This project does the same, in simple Python:

1. **Load** — read documents (built-in demo handbook, or your own `.txt` files from a folder)
2. **Chunk** — split each document into small pieces of 2 sentences
3. **Index** — convert every chunk into TF-IDF numbers (rare words get higher importance)
4. **Search** — convert the question the same way and find the best-matching chunk using cosine similarity
5. **Answer** — reply with that chunk, plus its source document and match score

The only difference from a full RAG product: instead of an LLM rewriting the answer, this chatbot returns the best-matching chunk directly. That keeps it free and runnable anywhere.

## Run it

```bash
python main.py          # interactive chat (demo documents or your folder)
python main.py --demo   # automatic demo with 7 sample questions
```

Requires Python 3.8+. Nothing to install.

## Example

```
You : How many paid leave days do employees get?
Bot : Employees get 14 paid leave days per year and 10 sick leave days.
      Leave requests must be submitted at least two days in advance
      through the HR portal.
      [Source: company_policy.txt | match: 42%]
```

## Use your own documents

Choose option 2 in the menu and give a folder path containing `.txt` files — for example your notes, a company handbook, or FAQs. The chatbot indexes them and answers from your files.

## What I learned building this

- How RAG systems retrieve relevant text before answering
- TF-IDF: why rare words matter more than common words
- Cosine similarity for comparing a question with documents
- Chunking documents so search finds precise answers

## Author

Waqar Younas — Full-Stack Developer (React, Node.js, Python, FastAPI)
GitHub: https://github.com/waqaryounas1428
