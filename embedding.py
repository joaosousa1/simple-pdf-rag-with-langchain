import os
from langchain_community.document_loaders import PyMuPDFLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Caminhos
DOCS_DIR = "./meus_documentos"
DB_DIR = "./vector_db"

os.environ["OMP_NUM_THREADS"] = "1"

def criar_base_conhecimento():
    docs = []
    # Carrega PDFs e Markdowns
    for arquivo in os.listdir(DOCS_DIR):
        caminho = os.path.join(DOCS_DIR, arquivo)
        if arquivo.endswith(".pdf"):
            loader = PyMuPDFLoader(caminho) # PyMuPDF é mais rápido e melhor com tabelas
            docs.extend(loader.load())
        elif arquivo.endswith(".md"):
            loader = UnstructuredMarkdownLoader(caminho)
            docs.extend(loader.load())

    # Divisão em Chunks pequenos para o modelo de 0.5B
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600, 
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(docs)

    # Modelo de Embedding (O "Bibliotecário")
    # v1.5 do Nomic é o padrão ouro para modelos leves em 2026
    embeddings = HuggingFaceEmbeddings(
        model_name="nomic-ai/nomic-embed-text-v1.5",
        model_kwargs={'trust_remote_code': True}
    )

    # Cria e salva a base persistente
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print(f"Sucesso! {len(chunks)} trechos indexados em {DB_DIR}")

if __name__ == "__main__":
    criar_base_conhecimento()
