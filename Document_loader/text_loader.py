from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain  # <-- correct import
from dotenv import load_dotenv

load_dotenv()

# Initialize model
model = ChatOpenAI()

# Create prompt
prompt = PromptTemplate(
    template="Write a summary for the following poem:\n{poem}",
    input_variables=['poem']
)

# Output parser
parser = StrOutputParser()

# Load document
loader = TextLoader(r'Document loader/ai_future.txt', encoding='utf-8')
docs = loader.load()

print(type(docs))
print(len(docs))
print(docs[0].page_content[:500])  # Preview first 500 chars
print(docs[0].metadata)

# Create chain
chain = LLMChain(
    llm=model,
    prompt=prompt,
    output_parser=parser
)

# Get summary
summary = chain.run({'poem': docs[0].page_content})
print(summary)