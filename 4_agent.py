from dotenv import load_dotenv
import requests

from langchain_groq import ChatGroq

from langchain_core.tools import tool

from langchain_community.tools import DuckDuckGoSearchRun

from langgraph.prebuilt import create_react_agent

# Load ENV
load_dotenv()

# Search Tool
search_tool = DuckDuckGoSearchRun()

# Weather Tool
@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather for a city.
    """

    url = (
        f"http://api.weatherstack.com/current"
        f"?access_key=YOUR_API_KEY"
        f"&query={city}"
    )

    response = requests.get(url)

    data = response.json()

    # Error handling
    if "current" not in data:
        return "Weather data not found."

    temp = data["current"]["temperature"]

    desc = data["current"]["weather_descriptions"][0]

    return (
        f"Current temperature in {city} "
        f"is {temp}°C with {desc}"
    )

# Groq LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# Create Agent
agent = create_react_agent(
    model=llm,
    tools=[search_tool, get_weather_data]
)

# Invoke Agent
response = agent.invoke({
    "messages": [
        (
            "user",
            "Identify the birthplace city of Kalpana Chawla and give its current temperature."
        )
    ]
})

# Final Output
print("\nFINAL RESPONSE:\n")

print(response["messages"][-1].content)