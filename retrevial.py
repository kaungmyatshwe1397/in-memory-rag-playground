from dotenv import load_dotenv
from ingestion import get_vector_store, ingest_if_new
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore


def format_docs(docs)->str:
    return "\n\n".join(doc.page_content for doc in docs)



prompt_template = ChatPromptTemplate.from_template(
    """ Answer the question based only on the following context:
    {context}

    Question: {question}

    Provide a clear and concise explanation in burmese."""
)

def data_retrieval_chain(vector_store: InMemoryVectorStore, llm=None):
    """ 
    Create a retrieval chain using LCEL (LangChain Expression Language).
#     Returns a chain that can be invoked with {"question": "..."}

#     Advantages over non-LCEL approach:
#     - Declarative and composable: Easy to chain operations with pipe operator (|)
#     - Built-in streaming: chain.stream() works out of the box
#     - Built-in async: chain.ainvoke() and chain.astream() available
#     - Batch processing: chain.batch() for multiple inputs
#     - Type safety: Better integration with LangChain's type system
#     - Less code: More concise and readable
#     - Reusable: Chain can be saved, shared, and composed with other chains
#     - Better debugging: LangChain provides better observability tools
    """ 
    if llm is None:
        load_dotenv()
        llm = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")
    retriever = vector_store.as_retriever(search_kwargs={"k":3})

    return (
        RunnablePassthrough.assign(
        context = (lambda x: x['question']) | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
        )

if __name__ == '__main__':
    print('='*40)
    ingest_if_new("sample.txt")
    print('='*40)

    print('='*40)
    print('Retrieving by using vector_store that data is ingested........')
    chain = data_retrieval_chain(get_vector_store())
    print('='*40)

    
    answer = chain.invoke({"question": "What is this document about?"})
    print("\nAnswer:\n", answer)

