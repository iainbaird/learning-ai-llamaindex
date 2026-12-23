# Demonstrates grouping related functions using BaseToolSpec.
# Exposes vehicle leasing calculations as a collection of tools.
# Uses a second LLM call to generate a natural language response.
# Explicitly specifies GBP to prevent incorrect currency assumptions.

import os
from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core.tools.tool_spec.base import BaseToolSpec


class VehicleLeasingToolSpec(BaseToolSpec):

    spec_functions = [
        "calculate_mileage_charge",
        "calculate_lease_cost"
    ]

    def calculate_mileage_charge(self, excess_miles: int) -> float:
        """Calculate the charge in pounds for excess mileage."""

        if type(excess_miles) is not int:
            raise TypeError("Excess mileage must be an integer.")

        if excess_miles < 0:
            raise ValueError("Excess mileage cannot be negative.")

        return round(excess_miles * 0.15, 2)

    def calculate_lease_cost(self, monthly_payment: float, months: int) -> float:
        """Calculate the total lease payments over a specified number of months."""

        return round(monthly_payment * months, 2)

tool_spec = VehicleLeasingToolSpec()

tools = tool_spec.to_tool_list()

for tool in tools:
    print("Tool name:", tool.metadata.name)
    print("Tool description:", tool.metadata.description)
    print("Tool schema:", tool.metadata.get_parameters_dict())
    print()

mileage_response = tools[0].call(excess_miles=1250)

lease_response = tools[1].call(
    monthly_payment=250,
    months=36
)

#print("Mileage charge:", mileage_response)
#print("Lease cost:", lease_response)

load_dotenv()

llm = OpenAI(
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"]
)

response = llm.predict_and_call(
    tools=tools,
    user_msg="I have exceeded my mileage allowance by 1250 miles. How much will I be charged?"
)

#print("LLM tool response:", response)

final_response = llm.complete(
    f"""
    Customer question:
    I have exceeded my mileage allowance by 1250 miles.
    How much will I be charged?

    Tool result (GBP): {response}

    Provide a friendly, natural response to the customer
    using the tool result. Do not invent additional charges.
    """
)

print("Final response:", final_response)