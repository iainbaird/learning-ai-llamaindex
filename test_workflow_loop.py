# Demonstrates loops and bounded retries in a LlamaIndex workflow.
# Simulates a vehicle availability service failing twice before succeeding.

import asyncio
from llama_index.core.workflow import (
    Workflow,
    Event,
    StartEvent,
    StopEvent,
    step
)
from llama_index.utils.workflow import draw_all_possible_flows

class RetryEvent(Event):
    attempt: int


class AvailabilityWorkflow(Workflow):

    @step
    async def initialise(self, ev: StartEvent) -> RetryEvent:

        return RetryEvent(attempt=1)


    @step
    async def check_availability(
        self, ev: RetryEvent
    ) -> RetryEvent | StopEvent:

        print("Attempt:", ev.attempt)

        # Simulate a successful response on the third attempt
        if ev.attempt == 4:

            return StopEvent(result="Vehicle available")

        # Enforce maximum attempts
        if ev.attempt >= 3:

            return StopEvent(result="Maximum attempts reached")

        print("Service unavailable. Retrying...")

        return RetryEvent(attempt=ev.attempt + 1)


async def main():

    workflow = AvailabilityWorkflow()
    draw_all_possible_flows(workflow, filename="workflow_loop.html")

    result = await workflow.run()

    print("Result:", result)


if __name__ == "__main__":
    asyncio.run(main())

# WORKFLOW LOOP - EXECUTION FLOW
#
# 1. StartEvent triggers initialise.
# 2. initialise returns RetryEvent with attempt=1.
# 3. check_availability receives RetryEvent.
# 4. If successful, return StopEvent with the result.
# 5. If the attempt limit is reached, return StopEvent
#    with an error message.
# 6. Otherwise, increment the attempt counter and
#    return RetryEvent, triggering the same step again.
#
# KEY CONCEPT
# Returning the same event type enables repeated execution.
# Application logic enforces the maximum attempt limit.
# Three attempts means one initial attempt and two retries.