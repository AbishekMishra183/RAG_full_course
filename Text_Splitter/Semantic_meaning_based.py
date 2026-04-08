from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Sample text
text = """
Machine learning is a branch of Artificial Intelligence that allows systems to learn from data.

Supervised learning uses labeled data to train models. It is commonly used in prediction tasks.

Unsupervised learning works with unlabeled data and finds hidden patterns.

Football is one of the most popular sports in the world. It is played by millions of people.

Basketball is another sport that is widely followed, especially in the United States.
"""

# Initialize embeddings
embeddings = OpenAIEmbeddings()

# Create semantic splitter
splitter = SemanticChunker(embeddings)

# Split text
docs = splitter.create_documents([text])

# Print results
for i, doc in enumerate(docs):
    print(f"\n--- Chunk {i+1} ---")
    print(doc.page_content)