from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
  ('system', 'You are a helpful {domain} expert'),
  ('human', 'Explain in simple term, What is {topic}')
])

prompt = chat_template.invoke({'domain': 'programing', 'topic': 'basic code'})

print(prompt)