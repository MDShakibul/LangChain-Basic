from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)



documents = [
  "Dhaka is the capital of bangladesh",
  "Delhi is the capital of India"
  "Paris is the capital of France"
]

result = embedding.embed_query(documents)

print(str(result))