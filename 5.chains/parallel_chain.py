from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel

os.environ['HF_HOME'] = 'D:/huggingface_cache'

llm = HuggingFacePipeline.from_model_id(
  model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
  task='text-generation', 
  pipeline_kwargs= dict(
    temperature = 0.5
  )
)

model1 = ChatHuggingFace(llm=llm)
model2 = ChatHuggingFace(llm=llm)


prompt_1 = PromptTemplate(
  template='General short and simple notes from the folloing text \n {text}',
  input_variables=['text']
)

prompt_2 = PromptTemplate(
  template='Generate 5 short question answer from the folloung text \n {text}',
  input_variables=['text']
)

prompt_3 = PromptTemplate(
  template='Merge the provided ote and quize into a single document \n note -> {notes} and {quiz}',
  input_variables=['notes', 'quiz']
)

parser = StrOutputParser();

parallel_chain = RunnableParallel({
  'notes': prompt_1 | model1 | parser,
  'quiz': prompt_2 | model2 | parser}
)


marge_chain = prompt_3 | model1 | parser

chain = parallel_chain | marge_chain

text='''

'''
result = chain.invoke({'text': text})
