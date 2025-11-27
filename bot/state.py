class OrderState:
    def __init__(self):
        self.order = {}
        self.last_item = None
        self.last_intent = None

    def add_item(self, item, qty):
        self.order[item] = self.order.get(item, 0) + qty
        self.last_item = item

    def get_order_summary(self):
        if not self.order:
            return "Your order is empty."
        msg = "Your current order:\n"
        for item, qty in self.order.items():
            msg += f"- {item}: {qty}\n"
        return msg
