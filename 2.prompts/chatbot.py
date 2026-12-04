from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatOpenAI(
  model="meta/muse-spark-1.3-contributor",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
)

chat_history=[
  SystemMessage(content='You are a helpful AI assistant')
]

while True:
  user_input = input('You: ')
  chat_history.append( HumanMessage(content= user_input))
  if user_input == 'exit':
    print(chat_history)
    break
  result = model.invoke(chat_history)
  chat_history.append(AIMessage(content=result.content))
  print('AI: ', result.content)
  