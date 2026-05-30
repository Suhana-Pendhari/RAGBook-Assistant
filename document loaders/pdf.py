from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


data = PyPDFLoader("pdfnotes.pdf")

docs = data.load()

spiltter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 10
)

chunks = spiltter.split_documents(docs)

print(chunks[0].page_content)
