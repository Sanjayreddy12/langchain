from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from typing import List
from pydantic import BaseModel, Field

load_dotenv()

# with this we don't need to define a search function, we can directly use the TavilySearch tool
tavily_search = TavilySearch(max_results=2)

class Sources(BaseModel):
    """
    A class representing the source used by agent.
    """ 
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """
    A class representing the response from the agent.
    """
    content: str = Field(description="The content of the response")
    sources: List[Sources] = Field(default_factory=list, description="The sources used by the agent to generate the response")

def main():
    llm = ChatOllama(model="qwen3.5:2b", temperature=0)
    tools = [tavily_search]
    agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)
    agent_response = agent.invoke({"messages": [HumanMessage(content="How is weather in bangalore, India?, try to use response format AgentResponse")]} )
    print(agent_response)
    return "success"

if __name__ == "__main__":
    main()
