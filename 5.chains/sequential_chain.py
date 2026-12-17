from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os
from langchain_core.prompts import PromptTemplate

os.environ['HF_HOME'] = 'D:/huggingface_cache'

llm = HuggingFacePipeline.from_model_id(
  model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
  task='text-generation', 
  pipeline_kwargs= dict(
    temperature = 0.5
  )
)

model = ChatHuggingFace(llm=llm)

template_1 = PromptTemplate(
  template='Generate a detailed report on {topic}',
  input_variables=['topic']
)

template_2 = PromptTemplate(
  template='Generate a 5 pointer summary from the following text \n {text}',
  input_variables=['text']
)

parser = StrOutputParser();

chain = template_1 | model | parser | template_2 | model | parser

result = chain.invoke('Book')

print(result)

chain.get_graph().print_ascii()
