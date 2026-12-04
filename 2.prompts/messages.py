from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatOpenAI(
  model="meta/muse-spark-1.3-contributor",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
)

messages = [
  SystemMessage(content='You are helpfull assistent'),
  HumanMessage(content='Tell me about python')
]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(messages)