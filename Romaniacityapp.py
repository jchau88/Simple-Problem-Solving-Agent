"""
RomaniaCityApp.py
    Interactive command-line application that uses the SimpleProblemSolvingAgent
    to find the best path between any two Romanian cities using four search
    algorithms: Greedy Best-First Search, A* Search, Hill Climbing, and
    Simulated Annealing.

"""

from SimpleProblemSolvingAgent import SimpleProblemSolvingAgent, ROMANIA_MAP


def display_cities(city_list: list) -> None:
    """Print a sorted list of all available Romania cities."""
    print("\nHere are all the possible Romania cities that can be traveled:")
    print(sorted(city_list))


def get_valid_city(prompt: str, city_list: list) -> str:
    """
    Generic helper: prompt for a city and keep asking until valid.
    """
    city = input(prompt).strip()
    while city not in city_list:
        city = input(f"Could not find {city}, please try again: ").strip()
    return city


def get_origin_and_destination(city_list: list) -> tuple:
    """
    Prompt the user for an origin and destination.
    Handles:
        1. City not found in map  → ask again.
        2. Destination == origin  → print error and restart both prompts.

    Returns (origin, destination) as a valid pair.
    """
    while True:
        origin = get_valid_city("Please enter the origin city: ", city_list)
        destination = get_valid_city("Please enter the destination city: ", city_list)

        if origin == destination:
            print("The same city can't be both origin and destination. Please try again.")
            # Loop back and ask for both cities again
            continue

        return origin, destination


def print_results(results: dict) -> None:
    """
    Display the search results for each algorithm in the required format:
        <Algorithm Name>
        <city1> → <city2> → ... → <cityN>
        Total Cost: <cost>
    """
    for algorithm_name, (path, cost) in results.items():
        print(f"\n{algorithm_name}")
        if path is None:
            print("No path found.")
        else:
            print(" → ".join(path))
            print(f"Total Cost: {cost}")


def main() -> None:
    """
    Main entry point for the Romania City Path-Finding App.

    Flow:
        1. Display all available cities.
        2. Prompt user for origin and destination (with validation).
        3. Run all four search algorithms via the SPSA agent.
        4. Print results.
        5. Ask user to continue or exit.
    """
    # Instantiate the Simple Problem-Solving Agent with the Romania map
    agent = SimpleProblemSolvingAgent()
    city_list = list(ROMANIA_MAP.keys())

    # Display cities once at the start
    display_cities(city_list)

    while True:
        # --- Input phase ---
        origin, destination = get_origin_and_destination(city_list)

        # --- Search phase ---
        results = agent.solve(origin, destination)

        # --- Output phase ---
        print_results(results)

        # --- Continue? ---
        again = input("\nWould you like to find the best path between the other two cities? ").strip().lower()
        if again not in ('yes', 'y'):
            break

    print("\nThank You for Using Our App")


if __name__ == "__main__":
    main()