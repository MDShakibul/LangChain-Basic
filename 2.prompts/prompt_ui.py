from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import load_prompt
import os

load_dotenv()

model = ChatOpenAI(
  model="meta/muse-spark-1.3-contributor",
  base_url="https://api.xkiro.com/v1",
  api_key=os.getenv("XKIRO_API_KEY")
)

st.header('Research Tool')

paper_input = st.selectbox("Select Research Paper Name",["Attention Is All You Need","BERT: Pre-training of deep bidirectional transformers","GPT-3: Language models are few-shot Learners","Diffusion Models beat GANS on Image Synthesis"])

style_input = st.selectbox("Select Explanation Style",["Beginner-Friendly","Technical","Code-Oriented","Mathematical"])

length_input = st.selectbox("Select Explanation Length",["Short (1-2 paragraphs)","Medium (3-5 paragraphs)","Long (Detailed explanation)"])


template = load_prompt('prompts/template.json')

prompt = template.invoke({
  'paper_input': paper_input,
  'style_input': style_input,
  'length_input': length_input,
})

if st.button('Summarize'):
  result = model.invoke(prompt)
  st.write(result.content)