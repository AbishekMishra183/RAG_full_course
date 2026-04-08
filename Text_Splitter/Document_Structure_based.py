from langchain_text_splitters import MarkdownHeaderTextSplitter

text = """
# Introduction
Machine learning is a branch of Artificial Intelligence.

## Types of Machine Learning
There are three main types:
- Supervised Learning
- Unsupervised Learning
- Reinforcement Learning

## Applications
Machine learning is used in recommendation systems, image recognition, and fraud detection.
"""

# Define headers to split on
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]

# Create splitter
splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

# Split text
docs = splitter.split_text(text)

# Print results
for i, doc in enumerate(docs):
    print(f"\n--- Chunk {i+1} ---")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)