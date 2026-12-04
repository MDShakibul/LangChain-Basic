""" from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv """
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

""" load_dotenv() """

""" embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=300) """
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Shakib Al Hasan is a famous Bangladeshi all-rounder known for his excellent batting and left-arm spin bowling.",
    "Mashrafe Mortaza is a former Bangladesh cricket captain famous for his leadership and fast bowling.",
    "Mushfiqur Rahim is a Bangladeshi wicketkeeper-batsman known for his consistency and excellent batting skills.",
    "Tamim Iqbal is a former Bangladesh opener known for his aggressive batting and powerful stroke play.",
    "Mahmudullah Riyad is a Bangladeshi all-rounder famous for his finishing ability and match-winning performances."
]

query = 'tell me about riyad'

doc_embedding = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)


scores = cosine_similarity([query_embedding], doc_embedding)[0]

index, score = sorted(list(enumerate(scores)), key = lambda x:x[1])[-1]

print(query)
print(documents[index])

