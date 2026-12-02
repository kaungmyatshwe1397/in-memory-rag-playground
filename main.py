from ingestion import ingest_if_new, vector_store
from retrevial import data_retrieval_chain

print ('Start ingesting data into vector_store')
ingest_if_new("sample.txt")

print('Use retrieval chain to retreive data from vector store')
chain = data_retrieval_chain(vector_store)

answer = chain.invoke({"question": "What is this document about?"})
print(answer)