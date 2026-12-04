from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()


model = ChatOpenAI(
  model="meta/muse-spark-1.3-contributor",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
)

class Persion(BaseModel):
  name: str = Field(description='name is the persion')
  age: int = Field(description='age of the persion')
  city: str = Field(description='name of the city the person belongs to')
  
parser = PydanticOutputParser(pydantic_object=Persion)

template = PromptTemplate(
  template="Give me the name, age and city of a fictional {place} person \n {format_instruction}",
  input_variables=['place'],
  partial_variables={'format_instruction': parser.get_format_instructions()}
)

#prompt = template.format({'place': 'bangladeshi'})

#result = model.invoke(prompt)

#final_result = parser.parse(result.content)

#print(final_result)

chain = template | model | parser

result = chain.invoke({'place': 'bangladeshi'})

print(result)