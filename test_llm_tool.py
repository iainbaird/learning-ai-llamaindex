import os
from dotenv import load_dotenv
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI

load_dotenv()


def calculate_mileage_charge(excess_miles: int) -> float:
    """Calculate the charge in pounds for exceeding the agreed mileage allowance."""

    if type(excess_miles) is not int:
        raise TypeError("Excess mileage must be an integer.")

    if excess_miles < 0:
        raise ValueError("Excess mileage cannot be negative.")

    print("Tool executed with:", excess_miles)

    return round(excess_miles * 0.15, 2)


mileage_tool = FunctionTool.from_defaults(
    fn=calculate_mileage_charge
)

def calculate_lease_cost(monthly_payment: float, months: int) -> float:
    """Calculate the total lease payments over a specified number of months."""

    print("Lease cost tool executed with:", monthly_payment, months)

    return round(monthly_payment * months, 2)


lease_tool = FunctionTool.from_defaults(
    fn=calculate_lease_cost
)

llm = OpenAI(
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"]
)

user_msg = (
    "My monthly lease payment is £250 for 36 months "
    "and I have exceeded my mileage allowance by 1250 miles. "
    "What is my total cost including the excess mileage charge?"
)

response = llm.predict_and_call(
    tools=[mileage_tool, lease_tool],
    user_msg=user_msg,
    allow_parallel_tool_calls=True
)

print("\nTool results:", response)

final_response = llm.complete(
    f"""
    Customer question: {user_msg}

    Tool results: {response}

    Answer the customer's question using the tool results.
    Provide a clear, friendly and accurate response.
    Do not invent additional charges.
    """
)

print("\nFinal response:", final_response)

