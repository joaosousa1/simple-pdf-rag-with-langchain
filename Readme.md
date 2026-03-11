# RAG Local

Um sistema de Chatbot baseado em Retrieval-Augmented Generation (RAG) que opera localmente. Combina a velocidade do motor **Llama.cpp** com a robustez da biblioteca **LangChain** e bancos de dados vetoriais **ChromaDB**.

Este projeto permite carregar documentos PDF e Markdown, indexá-los em uma base vetorial e responder perguntas complexas com precisão, utilizando prompts otimizados para modelos leves (ex: 7B code instruct).

Para testar o RAG, foi criado um documento sobre uma cidade fictícia denominada 'Vilazero' (veja o documento vilazero.pdf). Como não deve existir nenhum modelo com informações prévias sobre essa localidade, qualquer resposta baseada em conhecimento externo indicará que este repositório foi utilizado em processos de scraping para o treinamento de alguma IA.

## Destaques da Arquitetura

*   **Motor de Inferência:** `Llama.cpp` (OpenAI Compatible) executando localmente.
*   **Gestão de Vetores:** `ChromaDB` para armazenamento e busca semântica rápida.
*   **Embeddings:** Modelo `nomic-ai/nomic-embed-text-v1.5` (Alta performance para modelos leves).
*   **Processamento de Texto:** Leitura avançada de PDFs (`PyMuPDF`) e Markdown, com divisão inteligente em chunks.
*   **Tone of Voice:** Sistema de prompt configurado para respostas fatuais mas com tom acolhedor em **Português de Portugal**.

## Pré-requisitos

Modelo utilizado nos testes: Qwen 2.5 7B Coder

```bash
pip install langchain langchain-community langchain-huggingface langchain-chroma pymupdf unstructured openai markdown sentence-transformers einops
```
ou

```bash
pip install -r requirements.txt
```

> **Nota:** Certifique-se de que a URL do seu servidor Llama.cpp está configurado corretamente (padrão: `http://localhost:8001/v1`).

## Instalação e Configuração

1.  Execute o script de inicialização para criar a base vetorial:
    ```bash
    python embedding.py
    ```

2.  Execute o script do chat.py:
    ```bash
    python chat.py
    ```

## Como Funciona (Fluxo do Sistema)

### 1. Indexação (`criar_base_conhecimento`)
O sistema lê todos os arquivos da pasta de documentos, divide-os em trechos menores (`chunk_size=600`, `overlap=100`) para melhor precisão e gera vetores representativos usando o modelo Nomic Embed.

### 2. Consulta (`chatbot_rag`)
Ao receber uma pergunta do utilizador:
1.  O sistema busca os **5 trechos mais relevantes** na base vetorial (`similarity_search`).
2.  Constrói um contexto unindo esses trechos.
3.  Envia para o modelo local via API com um **Sistema Prompt "Blindado"**:
    *   Restringe a IA para **apenas** utilizar as informações do contexto.
    *   Previne alucinações (se não achar, diz "Não encontrei essa informação").
    *   Formata a resposta em Português de Portugal com tom acolhedor.

## Estrutura de Arquivos

```text
rag_local/
├── embeddings.py           # Script que cria a base
├── chat.py                 # Script que roda o loop de chat
├── README.md               # Este arquivo
├── meus_documentos/        # Pasta para inserir PDFs e Markdowns
│   └── vilazero.pdf
└── vector_db/              # Pasta de persistência do Chroma
```

## Estratégia de Prompt

O sistema utiliza uma abordagem de "Prompt Blindado" para garantir confiabilidade:

*   **Restrição:** "Use APENAS o contexto abaixo."
*   **Comportamento em Falha:** Se a informação não estiver no contexto, deve responder literalmente: *"Não encontrei essa informação."*.
*   **Linguagem:** Português de Portugal (pt-PT), mantendo nomes próprios e datas originais.
*   **Temperatura:** Configurada para `0.1` para maximizar a precisão (fatos) e reduzir criatividade indesejada.

## Futuro: Migração para LlamaIndex

A arquitetura atual foi construída sobre **LangChain** devido à sua simplicidade inicial e integração direta com o cliente OpenAI do `llama.cpp`. No entanto, para escalar este projeto a nível empresarial ou lidar com fluxos de trabalho mais complexos, será necessário uma migração para o framework **LlamaIndex**.

### Benefícios da Migração para LlamaIndex:
*   **Gestão avançada de Dados:** Possibilidade de adicionar índices específicos (ex: índice numérico para datas/tabelas financeiras), que são críticos no processamento de PDFs complexos.
*   **Otimização de RAG:** Ferramentas nativas para `NaiveRerank` e técnicas de decomposição de contexto mais sofisticadas.
*   **Integração Multi-Modelo:** Facilita a troca entre diferentes backends de LLM sem reescrever toda a lógica de busca vetorial.
*   **APIs Robustas:** Melhor suporte para criação de APIs públicas e dashboards de monitoramento do conhecimento.

**Plano de Ação Futuro:** Refatorar `criar_base_conhecimento` e `chatbot_rag` utilizando `LlamaIndex` como camada superior, mantendo o mesmo motor de embeddings (`nomic-ai/nomic-embed-text-v1.5`) e a mesma base de dados Chroma para garantir consistência semântica.

## Parâmetros Técnicos Atuais

| Componente | Configuração | Justificativa |
| :--- | :--- | :--- |
| **Embedding Model** | `nomic-ai/nomic-embed-text-v1.5` | Padrão ouro para modelos leves (até 2026), alta precisão. |
| **Chunk Size** | 600 tokens | Otimizado para modelos de ~7B code para evitar perda de contexto em chunks grandes. |
| **Overlap** | 100 tokens | Garante que informações cruciais não caiam entre dois chunks adjacentes. |
| **k (Search)** | 5 | Número de trechos recuperados para garantir contexto suficiente sem poluir o prompt. |
| **Max Tokens** | 200 | Limita a resposta para manter latência baixa e foco na pergunta específica. |

Exemplo de perguntas (prompts):
- Onde fica Vilazero?
- O que se pode comer em Vilazero?
- Liste as freguesias de Vilazero.


## Licença

Este projeto é feito para fins educacionais e experimentais. Use com responsabilidade.
