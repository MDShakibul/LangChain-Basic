from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()



model = ChatOpenAI(
  model="meta/muse-spark-1.3-contributor",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
)

template_1= PromptTemplate(
  template="Write a detailed report on {topic}",
  input_variables=['topic']
)

template_2= PromptTemplate(
  template="Write a 5 line summary on the following text./n {text}",
  input_variables=['text']
)

#prompt_1 = template_1.invoke({'topic':'Cricket'})

#result = model.invoke(prompt_1)

#prompt_2 = template_2.invoke({'text':result.content})

#result_1 = model.invoke(prompt_2)

#print(result_1.content)

parse = StrOutputParser()

chain = template_1 | model | parse | template_2 | model | parse

result = chain.invoke({'topic':'Cricket'})

print(result)


