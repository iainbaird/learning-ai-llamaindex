from llama_index.core.tools import FunctionTool


def calculate_mileage_charge(excess_miles: int) -> float:
    """Calculate the charge in pounds for exceeding the agreed mileage allowance."""

    if type(excess_miles) is not int:
        raise TypeError("Excess mileage must be an integer.")

    if excess_miles < 0:
        raise ValueError("Excess mileage cannot be negative.")

    return round(excess_miles * 0.15, 2)


mileage_tool = FunctionTool.from_defaults(
    fn=calculate_mileage_charge
)

result = mileage_tool.call(excess_miles=1000)

print(result)

print("\nTool name:", mileage_tool.metadata.name)
print("\nDescription:", mileage_tool.metadata.description)
print("\nParameter schema:")
print(mileage_tool.metadata.get_parameters_dict())

print("\nTesting invalid parameter type:")

result = mileage_tool.call(excess_miles=1000.5)

print(result)