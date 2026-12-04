from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = ChatOpenAI(
  model="meta/muse-spark-1.3-contributor",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
)

parser = JsonOutputParser();

template = PromptTemplate(
  template="Give me the name, age and city of a fictional person \n {format_instruction}",
  input_variables=[],
  partial_variables={'format_instruction': parser.get_format_instructions()}
)

#prompt = template.format()

#result = model.invoke(prompt)

#final_result = parser.parse(result.content)

#print(final_result)

chain = template | model | parser

result = chain.invoke({})

print(result)