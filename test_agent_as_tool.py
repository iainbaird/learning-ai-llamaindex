# Demonstrates using one LlamaIndex agent as a tool for another.
# The primary agent delegates mileage calculations to a specialist agent.

import os
import asyncio
from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core.agent.workflow import FunctionAgent

load_dotenv()

llm = OpenAI(
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"]
)


# Calculation tool
def calculate_mileage_charge(excess_miles: int) -> float:
    """Calculate the excess mileage charge in GBP."""

    if type(excess_miles) is not int:
        raise TypeError("Excess mileage must be an integer.")

    if excess_miles < 0:
        raise ValueError("Excess mileage cannot be negative.")

    print("Calculation tool executed:", excess_miles)

    return round(excess_miles * 0.15, 2)


# Specialist agent
mileage_agent = FunctionAgent(
    tools=[calculate_mileage_charge],
    llm=llm,
    system_prompt=(
        "You are a mileage specialist. "
        "Use the calculation tool to calculate excess mileage charges. "
        "All monetary values are in GBP."
    )
)


# Expose the specialist agent as a tool
async def mileage_specialist(question: str) -> str:
    """Delegate excess mileage enquiries to the mileage specialist."""

    print("Mileage specialist invoked:", question)

    response = await mileage_agent.run(user_msg=question)

    print("Specialist response:", response)

    return str(response)


# Primary agent
leasing_agent = FunctionAgent(
    tools=[mileage_specialist],
    llm=llm,
    system_prompt=(
        "You are a vehicle leasing assistant. "
        "Delegate excess mileage enquiries to the mileage specialist. "
        "Provide a friendly response to the customer."
    )
)


async def main():
    response = await leasing_agent.run(
        user_msg=(
            "I have exceeded my mileage allowance by 1250 miles. "
            "How much will I be charged?"
        )
    )

    print("Final response:", response)


if __name__ == "__main__":
    asyncio.run(main())

# AGENT AS TOOL - EXECUTION FLOW
#
# 1. Primary agent receives the customer question.
# 2. LLM selects the mileage_specialist tool.
# 3. Wrapper function invokes the specialist agent.
# 4. Specialist agent's LLM selects the calculation tool.
# 5. Calculation tool returns 187.5.
# 6. Specialist agent generates a natural language response.
# 7. Wrapper returns the response to the primary agent.
# 8. Primary agent's LLM generates the final response.
#
# KEY CONCEPT
# The specialist agent is exposed as a tool.
# The primary agent retains overall control.
# Each agent has its own responsibilities and available tools.