# Demonstrates conditional branching in a LlamaIndex workflow.
# Valid mileage triggers a calculation; invalid mileage stops execution.

import asyncio
from llama_index.core.workflow import (
    Workflow,
    Event,
    StartEvent,
    StopEvent,
    step
)
from llama_index.utils.workflow import draw_all_possible_flows

# Custom event
class ValidMileageEvent(Event):
    excess_miles: int


class MileageWorkflow(Workflow):

    @step
    async def validate_mileage(
        self, ev: StartEvent
    ) -> ValidMileageEvent | StopEvent:

        excess_miles = ev.excess_miles

        if type(excess_miles) is not int or excess_miles < 0:

            print("Validation failed")

            return StopEvent(result="Invalid mileage")

        print("Validation successful")

        return ValidMileageEvent(excess_miles=excess_miles)


    @step
    async def calculate_charge(
        self, ev: ValidMileageEvent
    ) -> StopEvent:

        print("Calculation step executed")

        charge = round(ev.excess_miles * 0.15, 2)

        return StopEvent(result=charge)


async def main():

    workflow = MileageWorkflow()
    draw_all_possible_flows(workflow, filename="workflow_branch.html")

    result = await workflow.run(excess_miles=-1250)

    print("Result:", result)


if __name__ == "__main__":
    asyncio.run(main())

# WORKFLOW BRANCHING - EXECUTION FLOW
#
# 1. Workflow generates a StartEvent.
# 2. validate_mileage checks the supplied value.
# 3. If valid:
#    - Return ValidMileageEvent.
#    - Execute calculate_charge.
#    - Return StopEvent containing the charge.
# 4. If invalid:
#    - Return StopEvent containing an error.
#    - Bypass the calculation step.
#
# KEY CONCEPT
# Conditional logic determines which event is returned.
# The returned event determines the next workflow step.
# Branching is controlled by application logic, not an LLM.