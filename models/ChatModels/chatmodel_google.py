from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-4-hydrogen')

result = model.invoke("What is the capital of Bangladesh?")

print(result.content[0]['text'])