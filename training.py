
from network import *
import loadingPGN
import random
import chess
import numpy as np
from config import DATASET_DIR, MAX_GAMES


# ============================================================
# config
# ============================================================

SEED = 325

TRAIN_SEED = 799
VALIDATION_SEED = 325

VALIDATION_GAMES = 2000

EPOCHS = 8
LEARNING_RATE = 0.001
BATCH_SIZE = 256
PATIENCE = 3

WEIGHT_DECAY = 0.01
DROPOUT = 0.5

OUTPUT_SIZE = 4608
HIDDEN_SIZE = 128

MODEL_PATH = "chez_model.json"


np.random.seed(SEED)
random.seed(SEED)


# ============================================================
# ENCODING TESTS
# ============================================================

print("Running promotion encoding tests...")

for fen in [
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/p7/4K3 b - - 0 1",
]:
    board = chess.Board(fen)

    for move in board.legal_moves:
        if move.promotion is not None:
            index = moveToIndex(move)
            recovered = indexToMove(index)

            assert recovered == move, (
                f"{move} -> {index} -> {recovered}"
            )

print("Promotion encoding tests passed!")


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading training games...")

trainingGames = loadingPGN.readRandomGames(
    DATASET_DIR,
    MAX_GAMES,
    split="train",
    seed=TRAIN_SEED
)

validationGames = loadingPGN.readRandomGames(
    DATASET_DIR,
    VALIDATION_GAMES,
    split="validation",
    seed=VALIDATION_SEED
)

print("Training games:", len(trainingGames))
print("Validation games:", len(validationGames))

if not trainingGames:
    raise ValueError("No training games loaded!")

if not validationGames:
    raise ValueError("No validation games loaded!")

print("\nEncoding positions...")

trainingData = encodeDataBase(trainingGames)
validationData = encodeDataBase(validationGames)

print("Training positions:", len(trainingData))
print("Validation positions:", len(validationData))

if len(trainingData) <= 100:
    raise ValueError("Insufficient training positions!")

if not validationData:
    raise ValueError("No validation positions produced!")


# ============================================================
# INITIALISE NETWORK
# ============================================================

nn = ChessNN([0, 0])

layer1 = layer(
    [0] * 768,
    HIDDEN_SIZE
)
layer1.initWeights()

layer2 = layer(
    [0] * HIDDEN_SIZE,
    OUTPUT_SIZE,
    activation=False
)
layer2.initWeights()

nn.initLayers(layer1)
nn.initLayers(layer2)


# ============================================================
# OUTPUT DIMENSION VALIDATION
# ============================================================

print("\nChecking move encoding dimensions...")

maxIndex = -1
minIndex = float("inf")
checkedPositions = 0

for inputs, target, fen in trainingData:
    board = chess.Board(fen)

    for move in board.legal_moves:
        index = moveToIndex(move)

        maxIndex = max(maxIndex, index)
        minIndex = min(minIndex, index)

        if index < 0 or index >= OUTPUT_SIZE:
            raise ValueError(
                f"Move index {index} exceeds output dimensions "
                f"at {fen}: {move}"
            )

    if target not in [
        moveToIndex(move)
        for move in board.legal_moves
    ]:
        raise ValueError(
            f"Training target is illegal at {fen}"
        )

    checkedPositions += 1

print("Checked positions:", checkedPositions)
print("Move index range:", minIndex, maxIndex)
print("Output dimensions validated!")


# ============================================================
# TEST POSITION
# ============================================================

testIndex = 100

testBoard = chess.Board(trainingData[testIndex][2])

print("\nTEST POSITION")
print(testBoard)
print(
    "Side to move:",
    "White" if testBoard.turn else "Black"
)
print(
    "Recorded move:",
    indexToMove(trainingData[testIndex][1])
)


# ============================================================
# INFERENCE
# ============================================================

def getLegalMoveProbabilities(nn, board):

    legalMoves = list(board.legal_moves)

    if not legalMoves:
        return []

    X = np.asarray(
        [flattening(encodingBoard(board))],
        dtype=np.float32
    )

    hidden, _ = nn.forwardHidden(X)

    outputLayer = nn.layers[-1]

    indices = [
        moveToIndex(move)
        for move in legalMoves
    ]

    logits = (
        outputLayer.weights[indices] @ hidden[0]
        + outputLayer.biases[indices]
    )

    probs = softmax(logits)

    return sorted(
        zip(legalMoves, probs),
        key=lambda item: item[1],
        reverse=True
    )


def showProbabilities(nn, board):

    predictions = getLegalMoveProbabilities(nn, board)

    for move, prob in predictions:
        print(
            f"{board.san(move):8} {float(prob):.2%}"
        )


def testLegalMovePredictions(nn):

    testFens = [
        chess.STARTING_FEN,
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/p7/4K3 b - - 0 1",
        "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1",
    ]

    for fen in testFens:

        board = chess.Board(fen)

        predictions = getLegalMoveProbabilities(
            nn,
            board
        )

        if not predictions:
            print("Terminal position handled correctly.")
            continue

        predictedMove = predictions[0][0]

        assert predictedMove in board.legal_moves

        assert (
            indexToMove(moveToIndex(predictedMove))
            == predictedMove
        )

    print("Legal-move prediction tests passed!")


# ============================================================
# EVALUATION
# ============================================================


def evaluateTopK(nn, data, batchSize=512):

    totalLoss = 0.0

    top1Correct = 0
    top3Correct = 0
    top5Correct = 0

    evaluated = 0
    skipped = 0

    outputLayer = nn.layers[-1]

    # --------------------------------------------------------
    # Prepare evaluation data
    # --------------------------------------------------------

    validData = []

    for inputs, target, fen in data:

        board = chess.Board(fen)

        legalMoves = list(board.legal_moves)

        if not legalMoves:
            skipped += 1
            continue

        indices = [
            moveToIndex(move)
            for move in legalMoves
        ]

        if target not in indices:
            raise ValueError(
                f"Illegal target {target} at {fen}"
            )

        validData.append((
            inputs,
            target,
            indices
        ))

    # --------------------------------------------------------
    # Vectorized evaluation
    # --------------------------------------------------------

    for start in range(0, len(validData), batchSize):

        batch = validData[start:start + batchSize]

        # Stack all input positions.
        X = np.asarray(
            [item[0] for item in batch],
            dtype=np.float32
        )

        targets = [
            item[1]
            for item in batch
        ]

        legalIndices = [
            item[2]
            for item in batch
        ]

        # One forward pass for the entire batch.
        hidden, _ = nn.forwardHidden(X)

        # Evaluate each position's legal moves.
        for i in range(len(batch)):

            indices = legalIndices[i]

            logits = (
                outputLayer.weights[indices] @ hidden[i]
                + outputLayer.biases[indices]
            )

            # Numerically stable softmax.
            shifted = logits - np.max(logits)

            expLogits = np.exp(shifted)

            probs = expLogits / np.sum(expLogits)

            # Find target probability.
            targetPosition = indices.index(targets[i])

            targetProb = float(probs[targetPosition])

            totalLoss -= np.log(
                max(targetProb, 1e-12)
            )

            
            # Simpler and exact ranking.
            rank = int(
                np.sum(probs > probs[targetPosition])
            )

            top1Correct += rank < 1
            top3Correct += rank < 3
            top5Correct += rank < 5

            evaluated += 1

    if evaluated == 0:
        raise ValueError("No evaluable positions!")

    return {
        "loss": totalLoss / evaluated,
        "top1": top1Correct / evaluated,
        "top3": top3Correct / evaluated,
        "top5": top5Correct / evaluated,
        "positions": evaluated,
        "skipped": skipped
    }


# ============================================================
# INITIAL EVALUATION
# ============================================================


evalSize = min(10_000, len(trainingData), len(validationData))

evalRng = random.Random(42)

trainIndices = list(range(len(trainingData)))
evalRng.shuffle(trainIndices)

trainEvalData = [
    trainingData[i] for i in trainIndices[:evalSize]
]
trainUpdateData = [
    trainingData[i] for i in trainIndices[evalSize:]
]

valEvalData = evalRng.sample(validationData, evalSize)

print(f"Evaluation sample size: {evalSize} per dataset")
print(f"Gradient-update positions: {len(trainUpdateData):,}")
print(f"Held-out train-metric positions: {len(trainEvalData):,}")

print("\nBEFORE TRAINING")

showProbabilities(nn, testBoard)


# ============================================================
# TRAINING
# ============================================================

bestValLoss = float("inf")

bestWeights = None
bestBiases = None

bestEpoch = 0
epochsWithoutImprovement = 0

print("\nSTARTING TRAINING")

for epoch in range(1, EPOCHS + 1):

    print(f"\nEpoch {epoch}/{EPOCHS}")

    nn.training(
        trainUpdateData,
        learningRate=LEARNING_RATE,
        epochs=1,
        batchSize=BATCH_SIZE,
        weightDecay=WEIGHT_DECAY,
        dropout=DROPOUT
    )

    trainResults = evaluateTopK(
        nn,
        trainEvalData
    )

    valResults = evaluateTopK(
    nn,
    valEvalData
)

    print(
        f"Train loss: {trainResults['loss']:.4f} | "
        f"Train top-1: {trainResults['top1']:.2%} | "
        f"Train top-3: {trainResults['top3']:.2%} | "
        f"Train top-5: {trainResults['top5']:.2%}"
    )

    print(
        f"Validation loss: {valResults['loss']:.4f} | "
        f"Validation top-1: {valResults['top1']:.2%} | "
        f"Validation top-3: {valResults['top3']:.2%} | "
        f"Validation top-5: {valResults['top5']:.2%}"
    )

    valLoss = valResults["loss"]

    if valLoss < bestValLoss:

        bestValLoss = valLoss
        bestEpoch = epoch
        epochsWithoutImprovement = 0

        bestWeights = [
            layerObj.weights.copy()
            for layerObj in nn.layers
        ]

        bestBiases = [
            layerObj.biases.copy()
            for layerObj in nn.layers
        ]

        nn.save(MODEL_PATH)

        print("New best model saved!")

    else:

        epochsWithoutImprovement += 1

        print(
            f"No improvement: "
            f"{epochsWithoutImprovement}/{PATIENCE}"
        )

    if epochsWithoutImprovement >= PATIENCE:

        print("\nEarly stopping triggered!")
        break


# ============================================================
# RESTORE BEST MODEL
# ============================================================

if bestWeights is None:
    raise RuntimeError("No valid checkpoint was created!")

for layerObj, weights, biases in zip(
    nn.layers,
    bestWeights,
    bestBiases
):

    layerObj.weights = weights.copy()
    layerObj.biases = biases.copy()


print("\nBEST MODEL RESTORED")

print("Best epoch:", bestEpoch)
print(f"Best validation loss: {bestValLoss:.4f}")


# ============================================================
# FINAL TESTS
# ============================================================

print("\nFINAL LEGAL-MOVE TEST")

testLegalMovePredictions(nn)

print("\nAFTER TRAINING")

showProbabilities(nn, testBoard)


weightsFinite = all(
    np.isfinite(layerObj.weights).all()
    and np.isfinite(layerObj.biases).all()
    for layerObj in nn.layers
)

print("\nAll parameters finite:", weightsFinite)

if not weightsFinite:
    raise RuntimeError("NaN or infinity in model parameters!")


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\nFINAL HELD-OUT EVALUATION")

results = evaluateTopK(
    nn,
    validationData
)

print("Positions evaluated:", results["positions"])
print("Terminal positions skipped:", results["skipped"])

print(f"Cross-entropy loss: {results['loss']:.4f}")
print(f"Top-1 accuracy: {results['top1']:.2%}")
print(f"Top-3 accuracy: {results['top3']:.2%}")
print(f"Top-5 accuracy: {results['top5']:.2%}")


# ============================================================
# SAVE FINAL MODEL
# ============================================================

nn.save(MODEL_PATH)

print("\nTRAINING RUN PASSED")
print("Model saved:", MODEL_PATH)


# ============================================================
# SAVE/LOAD VERIFICATION
# ============================================================

testInputs = np.asarray(
    [trainingData[100][0]],
    dtype=np.float32
)

beforeHidden, _ = nn.forwardHidden(testInputs)

beforeOutput = (
    nn.layers[-1].weights @ beforeHidden[0]
    + nn.layers[-1].biases
)


loadedNN = ChessNN([0, 0])

loadedNN.initLayers(
    layer([0] * 768, HIDDEN_SIZE)
)

loadedNN.initLayers(
    layer(
        [0] * HIDDEN_SIZE,
        OUTPUT_SIZE,
        activation=False
    )
)

loadedNN.load(MODEL_PATH)

afterHidden, _ = loadedNN.forwardHidden(testInputs)

afterOutput = (
    loadedNN.layers[-1].weights @ afterHidden[0]
    + loadedNN.layers[-1].biases
)

assert np.allclose(
    beforeOutput,
    afterOutput
), "Predictions changed after saving/loading!"

print("Save/load test passed!")
print("\nALL TESTS PASSED!")
