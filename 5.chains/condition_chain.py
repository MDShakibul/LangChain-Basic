from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
import os
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.runnables import RunnableBranch, RunnableLambda

load_dotenv()

model = ChatOpenAI(
  model="cohere/command-a-plus",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
)

class Feedback(BaseModel):
  sentiment: Literal['positive', 'negative'] = Field(description='Give the sentiment of the feedback')


parser_1 = StrOutputParser()
parser_2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
  template='Classify the sentiment of the following text into positive or negative \n {feedback} \n {format_instruction}',
  input_variables=['feedback'],
  partial_variables={'format_instruction': parser_2.get_format_instructions()}
)


classifier_chain = prompt1 | model | parser_2

#result = classifier_chain.invoke({'feedback':'This is a wonderful smartphone'})

prompt2 = PromptTemplate(
  template='Write an appropiate response to this positive feedback \n {feedback}',
  input_variables=['feedback']
)

prompt3 = PromptTemplate(
  template='Write an appropiate response to this negative feedback \n {feedback}',
  input_variables=['feedback']
)

branch_chain = RunnableBranch(
  (lambda x:x.sentiment == 'positive', prompt2 | model | parser_1),
  (lambda x:x.sentiment == 'negative', prompt3 | model | parser_1),
  RunnableLambda(lambda x: "Could not find sentiment")
)

chain = classifier_chain | branch_chain


result = chain.invoke({'feedback':'This is a terrible smartphone'})

print(result)




