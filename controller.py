last_decision = ""

def steering_decision(left, right):
    global last_decision

    if left and right:
        decision = "GO STRAIGHT"
    elif left:
        decision = "TURN LEFT"
    elif right:
        decision = "TURN RIGHT"
    else:
        decision = "NO LANE"

    # Print only when the decision changes
    if decision != last_decision:
        print(f"🚗 Steering: {decision}")
        last_decision = decision

    return decision


