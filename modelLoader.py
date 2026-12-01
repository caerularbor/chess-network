import chess
import numpy as np
import network
import config

def loadModel():
    model = network.ChessNN([])

    model.initLayers(network.layer([0] * 768, 128))
    model.initLayers(network.layer([0] * 128, 4608, activation = False))

    model.load("chez_model.json")

    return model


def predictMoves(model, board):
    encoded = network.flattening(network.encodingBoard(board))
    model.inputs = np.asarray(encoded, dtype = np.float32)

    logits = model.forward()

    predictions = network.legalMoveProbs(board, logits)
    predictions.sort(key = lambda item: item[1], reverse = True)

    return predictions