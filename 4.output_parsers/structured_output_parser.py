from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import( StructuredOutputParser, ResponseSchema )

load_dotenv()



model = ChatOpenAI(
  model="meta/muse-spark-1.3-contributor",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
)

schema = [
  ResponseSchema(name='fact_1', description='Fact 1 about the topic'),
  ResponseSchema(name='fact_2', description='Fact 2 about the topic'),
  ResponseSchema(name='fact_3', description='Fact 3 about the topic')
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
  template="Give 3 fact about {topic} \n {format_instruction}",
  input_variables=['topic'],
  partial_variables={'format_instruction': parser.get_format_instructions()}
)


#prompt = template.invoke({'topic': "Black hole"})
#result = model.invoke(prompt)
#final_result = parser.parse(result.content)
#print(final_result)chain = template | model | parser

chain = template | model | parser

result = chain.invoke({'topic': "Black hole"})
print(result)