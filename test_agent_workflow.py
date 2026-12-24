# Demonstrates multi-agent coordination using AgentWorkflow.
# The primary agent hands responsibility to a mileage specialist.

import os
import asyncio
from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core.agent.workflow import FunctionAgent, AgentWorkflow
from llama_index.core.agent.workflow import ToolCall, ToolCallResult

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
    name="MileageAgent",
    description="Handles excess mileage charges.",
    tools=[calculate_mileage_charge],
    llm=llm,
    system_prompt=(
        "You are a mileage specialist. "
        "Use the calculation tool to calculate excess mileage charges. "
        "All monetary values are in GBP."
    )
)


# Primary agent
leasing_agent = FunctionAgent(
    name="LeasingAgent",
    description="Handles general vehicle leasing enquiries.",
    tools=[],
    llm=llm,
    system_prompt=(
        "You are a vehicle leasing assistant. "
        "Hand off excess mileage enquiries to MileageAgent."
    ),
    can_handoff_to=["MileageAgent"]
)


# Create the multi-agent workflow
workflow = AgentWorkflow(
    agents=[leasing_agent, mileage_agent],
    root_agent=leasing_agent.name
)


async def main():
    handler = workflow.run(
        user_msg=(
            "I have exceeded my mileage allowance by 1250 miles. "
            "How much will I be charged?"
        )
    )

    async for event in handler.stream_events():
        if isinstance(event, ToolCall):
            print("Tool selected:", event.tool_name)
            print("Arguments:", event.tool_kwargs)

        elif isinstance(event, ToolCallResult):
            print("Tool result:", event.tool_output)

    response = await handler

    print("Final response:", response)


if __name__ == "__main__":
    asyncio.run(main())


# AGENT WORKFLOW - EXECUTION FLOW
#
# 1. AgentWorkflow starts with LeasingAgent.
# 2. LeasingAgent's LLM selects the handoff tool.
# 3. LLM supplies the destination agent and reason.
# 4. AgentWorkflow transfers control to MileageAgent.
# 5. MileageAgent's LLM selects the calculation tool.
# 6. MileageAgent executes the calculation tool.
# 7. The result (187.5) is returned to its LLM.
# 8. MileageAgent generates the final customer response.
#
# KEY CONCEPT
# AgentWorkflow manages the transfer of control.
# The LLM determines when a handoff is required.
# Permitted handoff destinations are configured by
# the application using can_handoff_to.