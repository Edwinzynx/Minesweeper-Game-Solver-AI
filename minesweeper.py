import numpy as np
import random

# ---------------------------------------
# Step 1: Create the Minesweeper board
# ---------------------------------------
def create_board(size, num_mines):
    board = np.zeros((size, size), dtype=int)
    mine_positions = random.sample(range(size * size), num_mines)

    for pos in mine_positions:
        x, y = divmod(pos, size)
        board[x][y] = -1

    for x in range(size):
        for y in range(size):
            if board[x][y] == -1:
                continue
            count = sum(
                1
                for i in range(max(0, x - 1), min(size, x + 2))
                for j in range(max(0, y - 1), min(size, y + 2))
                if board[i][j] == -1
            )
            board[x][y] = count
    return board


# ---------------------------------------
# Step 2: Fitness Function
# ---------------------------------------
def evaluate_fitness(board, move_sequence):
    size = len(board)
    revealed = np.full((size, size), False)
    flagged = np.full((size, size), False)

    for x, y in move_sequence:
        if revealed[x][y] or flagged[x][y]:
            continue
        if board[x][y] == -1:
            break  # Hit a mine, bad sequence
        revealed[x][y] = True
        if board[x][y] == 0:
            reveal_zeros(board, revealed, x, y)

    return np.sum(revealed)  # Number of safe cells revealed


def reveal_zeros(board, revealed, x, y):
    size = len(board)
    stack = [(x, y)]

    while stack:
        cx, cy = stack.pop()
        for i in range(max(0, cx - 1), min(size, cx + 2)):
            for j in range(max(0, cy - 1), min(size, cy + 2)):
                if not revealed[i][j] and board[i][j] != -1:
                    revealed[i][j] = True
                    if board[i][j] == 0:
                        stack.append((i, j))


# ---------------------------------------
# Step 3: Genetic Algorithm Functions
# ---------------------------------------
def generate_random_sequence(size, length):
    return [(random.randint(0, size - 1), random.randint(0, size - 1)) for _ in range(length)]


def crossover(seq1, seq2):
    point = random.randint(1, len(seq1) - 1)
    return seq1[:point] + seq2[point:]


def mutate(seq, size, mutation_rate=0.1):
    for i in range(len(seq)):
        if random.random() < mutation_rate:
            seq[i] = (random.randint(0, size - 1), random.randint(0, size - 1))
    return seq


def genetic_algorithm(board, population_size=100, generations=50, sequence_length=30):
    size = len(board)
    population = [generate_random_sequence(size, sequence_length) for _ in range(population_size)]

    for _ in range(generations):
        fitness_scores = [evaluate_fitness(board, seq) for seq in population]
        sorted_population = [seq for _, seq in sorted(zip(fitness_scores, population), reverse=True)]

        # Select top half
        population = sorted_population[:population_size // 2]

        # Crossover + Mutation
        children = []
        while len(children) < population_size // 2:
            parent1 = random.choice(population)
            parent2 = random.choice(population)
            child = crossover(parent1, parent2)
            child = mutate(child, size)
            children.append(child)

        population += children

    best_sequence = max(population, key=lambda seq: evaluate_fitness(board, seq))
    return best_sequence


# ---------------------------------------
# Step 4: Apply best sequence to board
# ---------------------------------------
def apply_solution(board, sequence):
    size = len(board)
    revealed = np.full((size, size), False)
    flagged = np.full((size, size), False)

    move_count = 0
    mine_hit = None
    move_log = []

    for x, y in sequence:
        if revealed[x][y] or flagged[x][y]:
            continue

        move_count += 1
        move_log.append(f"Move {move_count}: Trying cell ({x}, {y})")

        if board[x][y] == -1:
            flagged[x][y] = True
            mine_hit = (x, y)
            move_log.append(f"[MINE HIT] Mine hit at ({x}, {y})! Game Over.")
            break

        revealed[x][y] = True
        move_log.append(f"[SUCCESS] Safe! Cell ({x}, {y}) has clue: {board[x][y]}")

        if board[x][y] == 0:
            reveal_zeros(board, revealed, x, y)

    # Check if all safe cells are revealed
    total_safe = size * size - np.sum(board == -1)
    all_safe_revealed = np.sum(revealed) == total_safe

    # If all safe cells are revealed, flag all remaining as mines
    if all_safe_revealed:
        for i in range(size):
            for j in range(size):
                if not revealed[i][j]:
                    flagged[i][j] = True
        move_log.append("[VICTORY] All safe cells revealed! Remaining cells flagged as mines.")

    # Display final board
    display_board = np.full((size, size), "_", dtype=object)
    for i in range(size):
        for j in range(size):
            if flagged[i][j]:
                display_board[i][j] = "M"
            elif revealed[i][j]:
                display_board[i][j] = str(board[i][j])

    print("\n[LOG] Move-by-Move Log:")
    for entry in move_log:
        print(entry)

    print("\n[BOARD] Final Revealed Board (numbers = clues, _ = hidden, M = mine):")
    for row in display_board:
        print(" ".join(row))

    print(f"\n[STATS] Total Moves Made by AI: {move_count}")

    if all_safe_revealed:
        print("\n[SUCCESS] SUCCESS: All safe cells revealed.")
    else:
        print("\n[FAILURE] FAILURE: AI encountered a mine.")
        if mine_hit:
            print(f"[MINE HIT] Mine was hit at cell: {mine_hit}")

    print("MESSAGE: FAILURE")  # Added for clarity


# ---------------------------------------
# Run the solver
# ---------------------------------------
if __name__ == "__main__":
    size = 8
    num_mines = 10

    board = create_board(size, num_mines)
    print("Initial Game Board (-1 = mine, hidden from solver):")
    print(board)

    best_sequence = genetic_algorithm(board)
    apply_solution(board, best_sequence)
