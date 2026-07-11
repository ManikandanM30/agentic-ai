
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from dotenv import load_dotenv
import os
import requests
import gradio as gr
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun 
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain.agents import create_agent
from datetime import datetime

load_dotenv()

@tool
def get_current_time():
    """Get the current time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#print(get_current_time())

@tool
def get_weather_data(city:str) -> str:
    """
    This tool fetches the current weather data for given city using OpenWeatherMap
    """
    weather_api_key = os.getenv("WEATHER_API_KEY")
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={weather_api_key}&units=metric"
    response = requests.get(url)
    return response.json()


class Aiagent:
    def __init__(self):
        self.GROQ_API_KEY=os.getenv("GROQ_API_KEY")
        self.GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")

        self.llm=ChatGroq(
            api_key=self.GROQ_API_KEY,
            model_name="openai/gpt-oss-120b",
            temperature=0.7,
            max_tokens=512
            
            )
        self.embedding = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=self.GEMINI_API_KEY
        )
        self.vectorstore=Chroma(
            embedding_function=self.embedding,
            collection_name="scholarship_data",
            persist_directory="./vector_db"
        )

    def generate_response(self,prompt):
        print("LLM response")
        print(self.llm.invoke(prompt).content)

    def process_pdf(self,pdf_path):
        print("Processing PDF file...")
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        print(len(pages))
        #print(pages[0].metadata)
        #print(pages[0].page_content)
        #2. Splitting 
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        chunks=text_splitter.split_documents(pages)
        print("Number of chunks:")
        print(len(chunks))
        print("\nfirst chunk:")
        print(chunks[0].page_content)
        print("\nlast chunk:")
        print(chunks[-1].page_content)
        
        #3. Embeddings
        self.vectorstore.add_documents(chunks)       

        #4. Storing
    
    def llm_with_rag(self, prompt):
        # Retrieve from chunks and answer the question
        retriever = self.vectorstore.as_retriever(search_kwargs={'k': 2})

        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever,  # was: retreiver
            return_source_documents=True
        )
        response = qa_chain.invoke({ 'query': prompt })
        print(response)

    #4. Tools
    def llm_with_tools(self,prompt):
        llm_with_tools = self.llm.bind_tools([get_current_time])
        messages = [HumanMessage(prompt)]

        while True:
            ai_msg = llm_with_tools.invoke(messages)        # ask the LLM
            messages.append(ai_msg)

            if not ai_msg.tool_calls:                       # no tool calls?
                print(f" Final answer: {ai_msg.content}")
                return ai_msg.content                       #   → done

            print(f" Content is empty ({ai_msg.content!r}) — model is ASKING, not answering")
            for tool_call in ai_msg.tool_calls:              # else → run the requested tool(s)
                print(f"   runs: {tool_call['name']}({tool_call['args']})")
                tool_result = get_current_time.invoke(tool_call)
                messages.append(tool_result)
            # loop again — model now sees the tool result and gets asked once more
    def final_llm_with_tools(self,prompt):
        search_tool=DuckDuckGoSearchRun()
        tools=[get_current_time,get_weather_data,search_tool]
        agent= create_agent(model=self.llm,tools=tools)
        response=agent.invoke({'messages':[{'role':'user','content':prompt}]})
        result = response['messages'][-1].content
        print(result)
        return result
    def deploy_agent(self):
        iface = gr.Interface(
            fn=self.final_llm_with_tools,
            inputs=gr.Textbox(
                label="Ask your AI Agent",
                placeholder="e.g. What is the weather in Bhopal right now?",
                lines=2
            ),
            outputs=gr.Markdown(label="Response"),
            title="🤖 AI Agent — Web Search + Weather",
            description="This agent can search the web and fetch live weather data for any city.",
            examples=[
                ["Find the capital of Rajasthan and get its current weather."],
                ["What is the current market cap of NVIDIA?"],
                ["What is RAG in AI? Give me a brief explanation."]
            ]
        )
        iface.launch(share=True)


if __name__ == "__main__":
    agent=Aiagent()
    #agent.generate_response("What is the current time right now?")
    #agent.process_pdf("scholarship_info.pdf")
    #agent.llm_with_tools("What is the current time right now?")
    #agent.llm_with_rag('who is eligible for scholarship')
    #agent.llm_with_tools("What is the weather in madurai?")
    #agent.final_llm_with_tools("Who is the cm of tamilnadu?")
    agent.deploy_agent()
            

