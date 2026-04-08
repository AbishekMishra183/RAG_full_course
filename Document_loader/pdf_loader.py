from langchain_community.document_loaders import PyPDFLoader

# Load PDF
loader = PyPDFLoader('Gen_ai.pdf')

# Load all pages as documents
docs = loader.load()

# Check results
print(type(docs))       # Should be list
print(len(docs))        # Number of pages
print(docs[0].page_content[:500])  # Preview first 500 characters
print(docs[0].metadata)            # Metadata (source, page number, etc.)

#print(docs)