const board = document.getElementById("chessboard")
const piece = document.createElement("img");
let selectedSquare = null;


const startingPosition = [
    "bR", "bN", "bB", "bQ", "bK", "bB", "bN", "bR",
    "bP", "bP", "bP", "bP", "bP", "bP", "bP", "bP",
    "",   "",   "",   "",   "",   "",   "",   "",
    "",   "",   "",   "",   "",   "",   "",   "",
    "",   "",   "",   "",   "",   "",   "",   "",
    "",   "",   "",   "",   "",   "",   "",   "",
    "wP", "wP", "wP", "wP", "wP", "wP", "wP", "wP",
    "wR", "wN", "wB", "wQ", "wK", "wB", "wN", "wR"
];


for (let row = 0;row  < 8; row++){
    for (let col = 0; col < 8; col++){

        const square = document.createElement("div")
        square.classList.add("square")
        
        const pieceName = startingPosition[row * 8 + col]

        if (pieceName !== "") {
            const piece = document.createElement("img")

            piece.src = "../chez pieces/" + pieceName + ".svg";

            piece.style.width = "100%";
            piece.style.height = "100%";

            square.appendChild(piece);

        }
        board.appendChild(square);

        square.addEventListener("click", function(){
            

            if (selectedSquare === null) {
                if (square.querySelector("img")) {
                    selectedSquare = square;
                    square.classList.add("selected");
                }
            }

            else if (selectedSquare === square) {
                selectedSquare.classList.remove("selected");
                selectedSquare = null;
            }

            else {
                const movingPiece = selectedSquare.querySelector("img");
                const movingColour = movingPiece.src.split("/").pop()[0];

                const targetPiece = square.querySelector("img");

                if (targetPiece) {
                    const targetColour = targetPiece.src.split("/").pop()[0];

                    if (targetColour === movingColour) {
                        selectedSquare.classList.remove("selected");
                        selectedSquare = square;
                        square.classList.add("selected");
                        return;
                    }
                    
                    targetPiece.remove();
                }
                const capturedPiece = square.querySelector("img");
                if (capturedPiece) {
                    capturedPiece.remove();
                }

                square.appendChild(movingPiece);

                selectedSquare.classList.remove("selected");
                selectedSquare = null;
            }
        })

        if ((row + col) % 2 === 1) {
            square.classList.add("light");

            
        }
        else {
            square.classList.add("dark")
        }


        
        
    }
}