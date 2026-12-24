# Demonstrates a basic event-driven LlamaIndex workflow.
# No LLM or agent is required.

import asyncio
from llama_index.core.workflow import (
    Workflow,
    StartEvent,
    StopEvent,
    step
)


class MileageWorkflow(Workflow):

    @step
    async def calculate_charge(self, ev: StartEvent) -> StopEvent:

        excess_miles = ev.excess_miles

        charge = round(excess_miles * 0.15, 2)

        return StopEvent(result=charge)


async def main():

    workflow = MileageWorkflow()

    result = await workflow.run(excess_miles=1250)

    print("Mileage charge: £", result, sep="")


if __name__ == "__main__":
    asyncio.run(main())


# WORKFLOW - EXECUTION FLOW
#
# 1. workflow.run() generates a StartEvent containing
#    the excess mileage value.
# 2. Workflow identifies the step accepting StartEvent.
# 3. calculate_charge executes the calculation.
# 4. The step returns a StopEvent containing the result.
# 5. Workflow terminates and returns the result.
#
# KEY CONCEPT
# Events determine which workflow steps execute.
# No LLM is involved in the decision-making process.