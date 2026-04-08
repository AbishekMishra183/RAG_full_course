from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader

Loader=DirectoryLoader(
    path='Books',
    glob='*.pdf',
    loader_cls=PyPDFLoader


)
docs=Loader.lazy_load()

for document in docs:
    print(document.metadata)