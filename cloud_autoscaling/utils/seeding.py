EVALUATION_SEEDS = {
    "daily": list(range(1000, 1010)),
    "volatile": list(range(2000, 2010)),
    "shifted_peak": list(range(3000, 3010)),
}

TRAINING_SEEDS = [42, 123, 456]

# Seeds for the greedy evaluation during training (learning curve only).
# Disjoint from training and final evaluation seeds.
VALIDATION_SEEDS = {
    "daily": list(range(500, 505)),
    "volatile": list(range(600, 605)),
    "shifted_peak": list(range(700, 705)),
}
