from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch

load_dotenv()

# with this we don't need to define a search function, we can directly use the TavilySearch tool
tavily_search = TavilySearch(max_results=2)

def main():
    llm = ChatOllama(model="qwen3.5:2b", temperature=0)
    tools = [tavily_search]
    agent = create_agent(model=llm, tools=tools)
    agent_response = agent.invoke({"messages": [HumanMessage(content="How is weather in bangalore, India?")]})
    print(agent_response)
    return "success"

if __name__ == "__main__":
    main()
