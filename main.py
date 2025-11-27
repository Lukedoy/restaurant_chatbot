from bot.state import OrderState
from bot.bot_logic import ChatBot

state = OrderState()
bot = ChatBot(model_name="rf")  # can switch to rf or nn

print("Welcome to Restaurant Chatbot! Type 'quit' to exit.")

while True:
    user = input("You: ")
    if user.lower() == "quit":
        print("Bot: Goodbye!")
        break
    reply = bot.handle(user, state)
    print("Bot:", reply)

