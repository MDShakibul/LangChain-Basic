from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

""" from dotenv import load_dotenv
import os
load_dotenv()

model = ChatOpenAI(
  model="meta/muse-spark-1.3-contributor",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
) """

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

import os
os.environ['HF_HOME'] = 'D:/huggingface_cache'

llm = HuggingFacePipeline.from_model_id(
  model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
  task='text-generation', 
  pipeline_kwargs= dict(
    temperature = 0.5
  )
)


model = ChatHuggingFace(llm=llm)


prompt = PromptTemplate(
  template="Generate only 5 intersting facts about {topic}",
  input_variables=['topic']
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke('Book')

print(result)

chain.get_graph().print_ascii()