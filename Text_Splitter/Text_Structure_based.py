from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Machine learning is a branch of Artificial Intelligence that focuses on enabling computers 
to learn from data. It allows systems to improve their performance without being explicitly programmed.

There are different types of machine learning. Supervised learning uses labeled data, while 
unsupervised learning finds patterns in unlabeled data. Reinforcement learning is based on trial and error.

Machine learning is widely used in real-world applications such as recommendation systems, 
image recognition, speech processing, and fraud detection.
"""

# Create splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=30
)

# Split text
chunks = splitter.split_text(text)

# Print results
for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---\n{chunk}")