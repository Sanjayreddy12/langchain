from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient()

@tool
def search (query: str) -> str:
    """
    A simple search tool that returns a string indicating the query being searched.
    Args:
        query (str): The search query.
    Returns:
        str: A string indicating the query being searched.
    """
    print(f"Searching for: {query}")
    return tavily.search(query=query, max_results=2)


def main():
    llm = ChatOllama(model="qwen3.5:2b", temperature=0)
    tools = [search]
    agent = create_agent(model=llm, tools=tools)
    agent_response = agent.invoke({"messages": [HumanMessage(content="How is weather in bangalore, India?")]})
    print(agent_response)
    return "success"

if __name__ == "__main__":
    main()
