from .base import Agent


class HumanAgent(Agent):

    def select_action(self, state, legal_actions) -> int:

        while True:

            print(f"Legal actions: {legal_actions}")

            try:

                action = int(input("Enter your move: "))

                if action in legal_actions:
                    return action

                print("Illegal move. Try again.")

            except ValueError:

                print("Please enter a valid integer.")