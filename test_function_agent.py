# Demonstrates a LlamaIndex FunctionAgent using two vehicle leasing tools.
# The agent selects tools, processes their results and generates a final response.

import os
import asyncio
from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core.agent.workflow import FunctionAgent

load_dotenv()


def calculate_mileage_charge(excess_miles: int) -> float:
    """Calculate the excess mileage charge in pounds (GBP)."""

    if type(excess_miles) is not int:
        raise TypeError("Excess mileage must be an integer.")

    if excess_miles < 0:
        raise ValueError("Excess mileage cannot be negative.")

    print("Mileage tool executed:", excess_miles)

    return round(excess_miles * 0.15, 2)


def calculate_lease_cost(monthly_payment: float, months: int) -> float:
    """Calculate the total monthly lease payments in pounds (GBP)."""

    print("Lease cost tool executed:", monthly_payment, months)

    return round(monthly_payment * months, 2)


llm = OpenAI(
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"]
)

agent = FunctionAgent(
    tools=[calculate_mileage_charge, calculate_lease_cost],
    llm=llm,
    system_prompt=(
        "You are a helpful vehicle leasing assistant. "
        "Use the available tools for calculations. "
        "All monetary values are in GBP."
    )
)


async def main():
    response = await agent.run(
        user_msg=(
            "My monthly lease payment is £250 for 36 months "
            "and I have exceeded my mileage allowance by 1250 miles. "
            "What is my total cost including the excess mileage charge?"
        )
    )

    print("Agent response:", response)


if __name__ == "__main__":
    asyncio.run(main())