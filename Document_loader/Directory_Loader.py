from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader

Loader=DirectoryLoader(
    path='Books',
    glob='*.pdf',
    loader_cls=PyPDFLoader


)
docs=Loader.load()
print(len(docs))
print(docs[20].page_content)
print(docs[20].metadata)

### aba yo code lekhada kheri yeta problem huncha k vanda kheri 2 ota pdf load garna ta 
### yati dheri time lagauncha  if 100 pdf vaye ta jhan kati dherai time lagthyo hola teivayrw it take more space in RAM
### yo problem lai solve garna ko lagi There is a concept of the Lazy Loading 