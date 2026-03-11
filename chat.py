import openai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Conexão com o Servidor Llama.cpp (OpenAI Compatible)
client = openai.OpenAI(base_url="http://localhost:8001/v1", api_key="sk-no-key-required")

# 2. Carregar a Base Vetorial (Apenas leitura)
embeddings = HuggingFaceEmbeddings(model_name="nomic-ai/nomic-embed-text-v1.5", 
                                   model_kwargs={'trust_remote_code': True})
vector_db = Chroma(persist_directory="./vector_db", embedding_function=embeddings)

def chatbot_rag(pergunta):
    # Busca os 3 trechos mais parecidos
    busca = vector_db.similarity_search(pergunta, k=5)
    contexto = "\n---\n".join([doc.page_content for doc in busca])

    # System Prompt "Blindado" para modelos 7B code, neste modo ele copia literalmente do doc
    #prompt_sistema = (
    #    "Você é um assistente estritamente fatual. "
    #    "Use APENAS o contexto abaixo. Se não souber, diga 'Não encontrado'.\n"
    #    f"CONTEXTO:\n{contexto}"
    #)

    # System Prompt "Mais acolhedor" para modelos 7B code
    prompt_sistema = (
        "Você é um assistente estritamente factual. Que apenas consulta dos fatos nos documentos lidos em contexo."
        "Use APENAS o contexto de forma precisa, mas apresenta a resposta num tom acolhedor e articuado em Português de Portugal. Mantem os nomes próprios e datas exatamente como no original. Se não souber, diga 'Não encontrei essa informação.'.\n"
        f"CONTEXTO:\n{contexto}"
    )

    # Chamada via API (Instantânea)
    response = client.chat.completions.create(
        model="local-model",
        messages=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": pergunta}
        ],
        temperature=0.1, # Precisão total
        max_tokens=200
    )

    return response.choices[0].message.content

# Loop de Chat
if __name__ == "__main__":
    print("Digite 'sair' para encerrar")
    while True:
        user_input = input("\nPrompt do utilizador: ")
        if user_input.lower() == "sair": break
        
        resposta = chatbot_rag(user_input)
        print(f"\nIA: {resposta}")
