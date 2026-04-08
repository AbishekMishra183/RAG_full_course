from langchain_text_splitters import CharacterTextSplitter

from langchain_community.document_loaders import PyPDFLoader

loader= PyPDFLoader('Books/Gen_ai.pdf')
docs=loader.load()

splitter = CharacterTextSplitter(

    chunk_size=100,
    chunk_overlap=0,
    separator=''
)

result=splitter.split_documents(docs)
print(result)

print(result[0].page_content)# first chunk ko page content herna lai yasai gari sabbai chunks ko herna milxa page content 